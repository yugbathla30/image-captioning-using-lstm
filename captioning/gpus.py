"""Works through a queue of experiments on every GPU of this machine at the same time.

Each experiment gets a GPU of its own. The experiments are independent, so both T4s of a Kaggle session
stay busy without ever waiting for each other, which splitting one experiment over two GPUs cannot do.

    f1_strong_full                 one experiment per line, most important first
    s0_classic seed=2              the same experiment with other random numbers

A free GPU takes the first experiment that can start. If its image features do not exist yet, all free GPUs
extract them together. Everything finished is skipped, so the queue can run again in the next session.
When something fails, only the experiments that need it are left out.

CAPTIONING_CACHE_GB limits how much disk space the image features may take.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import CONFIG_DIR, GRIDS, Config, load_config
from .dataset import CaptionData
from .images import SHARD_ROWS, shard_path, shard_rows


def is_finished(cfg: Config, runs_dir: Path) -> bool:
    """Whether an experiment is trained, so it can be skipped without loading anything."""
    marker = Path(runs_dir) / cfg.run_name / "finished.json"
    return marker.exists() and json.loads(marker.read_text())["epochs"] >= cfg.epochs


NOISE = ("oneDNN", "cuda_", "computation_placer", "All log messages", "Picked up", "I0000", "E0000", "W0000", "PTBTokenizer", "s/step")
SCORING_MINUTES = 12  # kept free after training for tuning the search and writing captions
SEARCHES = {"single": ["greedy", "beam5"], "two_layer": ["greedy", "beam5", "tuned"]}


@functools.cache
def _config(name: str, configs: Path, seed: int) -> Config:
    return load_config(name, configs, seed=seed)


@dataclass(frozen=True)
class Job:
    """One line of the queue."""

    name: str
    seed: int = 1
    configs: Path = CONFIG_DIR

    @property
    def config(self) -> Config:
        return _config(self.name, self.configs, self.seed)

    @property
    def run(self) -> str:
        return self.config.run_name

    def images(self, runs: Path) -> int | None:
        """How many training images it still needs features of. A trained model only needs the other splits."""
        return 0 if is_finished(self.config, runs) else self.config.train_images

    def missing(self, runs: Path, split: str) -> list[str]:
        """Searches whose captions have not been written yet. The two-layer models also get a tuned search."""
        return [s for s in SEARCHES[self.config.decoder] if not (runs / self.run / "predictions" / f"{split}_{s}.json").exists()]

    def done(self, runs: Path) -> bool:
        return not self.missing(runs, "val") and not self.missing(runs, "test")


def read_queue(path: Path, configs: Path = CONFIG_DIR) -> list[Job]:
    jobs = []
    for line in Path(path).read_text().splitlines():
        if words := line.split("#")[0].split():
            jobs.append(Job(words[0], *(int(w.removeprefix("seed=")) for w in words[1:]), configs=Path(configs)))
    return list(dict.fromkeys(jobs))


def find_gpus() -> list[str]:
    """Numbers of the NVIDIA GPUs. CAPTIONING_GPUS overrides them, for example "0" to use only one."""
    if "CAPTIONING_GPUS" in os.environ:
        return os.environ["CAPTIONING_GPUS"].split(",")
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
        return r.stdout.split() if r.returncode == 0 else []
    except FileNotFoundError:
        return []


def _name(device: str) -> str:
    return {"tpu": "TPU", "": "CPU"}.get(device, f"GPU {device}")


@dataclass
class Task:
    """A running command. `job` is None while it extracts features."""

    process: subprocess.Popen
    device: str
    encoder: str
    job: Job | None = None
    began: float = field(default_factory=time.time)


class Scheduler:
    def __init__(self, folders, queue: Path, devices: list[str], minutes: float | None, configs: Path = CONFIG_DIR,
                 encoder_weights: str | None = "imagenet", log: Callable[[str], None] = print):
        self.folders, self.queue, self.configs, self.log = folders, Path(queue), Path(configs), log
        self.data: CaptionData = folders.load()
        self.devices, self.weights = devices, encoder_weights
        self.ends = time.time() + 60 * minutes if minutes else float("inf")
        self.suffix = ".npy" if os.environ.get("KERAS_BACKEND") == "torch" else ".tfrecord"
        self.tasks: dict[str, Task] = {}
        self.failed: set[Job] = set()
        self.broken: set[str] = set()  # encoders whose features could not be extracted
        self.paused: set[Job] = set()
        self.scoring: list[subprocess.Popen] = []

    # Commands

    def _launch(self, device: str, arguments: list[str], label: str) -> subprocess.Popen:
        f = self.folders
        f.runs.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, "TF_FORCE_GPU_ALLOW_GROWTH": "true", "TF_CPP_MIN_LOG_LEVEL": "2"}
        if device != "tpu":
            environment["CUDA_VISIBLE_DEVICES"] = device
        command = [sys.executable, "-u", "-m", "captioning", "--data", str(f.data), "--cache", str(f.cache), "--runs", str(f.runs),
                   "--configs", str(self.configs), *arguments]
        process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   errors="replace")
        logs = f.runs / "logs"
        logs.mkdir(exist_ok=True)

        def copy() -> None:
            with open(logs / f"{label}.log", "a") as file:
                for line in process.stdout:
                    file.write(line)
                    file.flush()
                    if not any(n in line for n in NOISE) and line.strip():
                        print(f"{_name(device)} {line}", end="", flush=True)

        threading.Thread(target=copy, daemon=True).start()
        return process

    def _start_job(self, device: str, job: Job) -> None:
        cfg = job.config
        arguments = ["run", job.name, "--seed", str(job.seed), "--encoder-weights", self.weights or "none"]
        if self.ends != float("inf"):
            arguments += ["--max-minutes", f"{(self.ends - time.time()) / 60 - SCORING_MINUTES:.1f}"]
        self.log(f"{_name(device)}: starting {job.run}  ({cfg.stage or cfg.description})")
        self.tasks[device] = Task(self._launch(device, arguments, job.run), device, cfg.encoder, job)

    def _start_features(self, devices: list[str], encoder: str, images: int | None) -> None:
        count = "all" if images is None else str(images)
        self.log(f"{encoder}: extracting the features of {count} training images on {len(devices)} device(s)")
        for i, device in enumerate(devices):
            arguments = ["features", encoder, "--train-images", count, "--part", f"{i}/{len(devices)}",
                         "--encoder-weights", self.weights or "none"]
            self.tasks[device] = Task(self._launch(device, arguments, f"features_{encoder}_{i}"), device, encoder)

    # Features on disk

    def _shards(self, encoder: str, images: int | None) -> list[Path]:
        folder = self.folders.cache / encoder
        return [shard_path(folder, split, i, self.suffix) for split, limit in (("val", None), ("test", None), ("train", images))
                for i in range(len(shard_rows(self.data, split, limit)))]

    def _ready(self, encoder: str, images: int | None) -> bool:
        return all(p.exists() for p in self._shards(encoder, images))

    def _free(self) -> float:
        """How many bytes new features may take."""
        cache, limit = self.folders.cache, float(os.environ.get("CAPTIONING_CACHE_GB", "inf"))
        used = sum(f.stat().st_size for f in cache.glob("*/*")) if limit != float("inf") else 0
        return min(shutil.disk_usage(cache).free, 1e9 * limit - used)

    def _make_room(self, encoder: str, images: int | None, waiting: list[Job]) -> bool:
        """Delete feature sets that nothing needs any more until the new ones fit. False if they cannot fit yet."""
        _, grid, numbers = GRIDS[encoder]
        missing = sum(not p.exists() for p in self._shards(encoder, images))
        needed = missing * SHARD_ROWS * grid**2 * numbers * 2 * 1.02 + 2e9
        self.folders.cache.mkdir(parents=True, exist_ok=True)
        in_use = {t.encoder for t in self.tasks.values()} | {encoder}
        wanted = {j.config.encoder for j in waiting}
        others = [d for d in self.folders.cache.iterdir() if d.is_dir() and d.name in GRIDS and d.name not in in_use]
        for d in sorted(others, key=lambda d: d.name in wanted):  # sets without a waiting experiment go first
            if self._free() >= needed:
                break
            if d.name in wanted and self.tasks:
                break  # rather wait for a running experiment than extract the same features twice
            self.log(f"deleting the {d.name} features to make room")
            shutil.rmtree(d)
        return self._free() >= needed

    # The loop

    def _collect(self) -> None:
        """Handle commands that have ended."""
        for device, task in list(self.tasks.items()):
            code = task.process.poll()
            if code is None:
                continue
            del self.tasks[device]
            minutes = (time.time() - task.began) / 60
            if task.job is None:
                if code:
                    self.log(f"{_name(device)}: extracting the {task.encoder} features FAILED with exit code {code}, "
                             f"see logs/features_{task.encoder}_*.log")
                    self.broken.add(task.encoder)
                else:
                    self.log(f"{_name(device)}: {task.encoder} features done in {minutes:.0f} min")
            elif code == 0:
                self.log(f"{_name(device)}: {task.job.run} finished in {minutes:.0f} min")
                self.scoring.append(self._launch("", ["score", task.job.run, "--split", "val"], "score"))
            elif code == 3:
                self.paused.add(task.job)
            else:
                self.log(f"{_name(device)}: {task.job.run} FAILED with exit code {code}, see logs/{task.job.run}.log")
                self.failed.add(task.job)

    def _waiting(self) -> list[Job]:
        """Unfinished experiments. The file is read again each time, so it can be edited while this runs."""
        busy = {t.job for t in self.tasks.values()}
        return [j for j in read_queue(self.queue, self.configs)
                if j not in busy | self.failed | self.paused and not j.done(self.folders.runs)]

    def _parent_done(self, job: Job) -> bool:
        parent = job.config.init_from
        return parent is None or (self.folders.runs / parent / "finished.json").exists()

    def _start_next(self, device: str, waiting: list[Job]) -> bool:
        for job in waiting:
            cfg = job.config
            if not self._parent_done(job):
                continue
            images = job.images(self.folders.runs)
            if self._ready(cfg.encoder, images):
                self._start_job(device, job)
                return True
            if cfg.encoder in self.broken or any(t.job is None and t.encoder == cfg.encoder for t in self.tasks.values()):
                continue  # its features cannot be extracted, or are being extracted now
            if self._make_room(cfg.encoder, images, waiting):
                free = [d for d in self.devices if d not in self.tasks]
                self._start_features(free, cfg.encoder, images)
                return True
        return False

    def run(self) -> bool:
        """Work until the queue is done or the time is up. Returns whether everything is done."""
        watch = _watch_gpus(self.folders.runs / "logs" / "gpu_usage.csv") if self.devices != ["tpu"] else None
        try:
            while True:
                self._collect()
                self.scoring = [p for p in self.scoring if p.poll() is None]
                waiting = self._waiting()
                time_left = self.ends - time.time() > 60 * (SCORING_MINUTES + 5)
                for device in self.devices:
                    if device not in self.tasks and time_left and self._start_next(device, waiting):
                        waiting = self._waiting()
                if not self.tasks:
                    break
                time.sleep(float(os.environ.get("CAPTIONING_POLL", 3)))
        except BaseException:
            for task in self.tasks.values():
                task.process.terminate()
            raise
        finally:
            if watch:
                watch.terminate()
        for p in self.scoring:
            p.wait()
        left = self._waiting()
        for j in self.paused:
            self.log(f"{j.run}: paused at the time limit, continues in the next session")
        for j in left:
            why = (f" (starts from {j.config.init_from}, which is not finished)" if not self._parent_done(j)
                   else f" (the {j.config.encoder} features are missing)" if j.config.encoder in self.broken else "")
            self.log(f"{j.run}: not started yet{why}")
        for j in self.failed:
            self.log(f"{j.run}: FAILED, see logs/{j.run}.log")
        self.log(usage_summary(self.folders.runs / "logs" / "gpu_usage.csv"))
        return not (left or self.paused or self.failed)


def _watch_gpus(path: Path) -> subprocess.Popen | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                                 "-l", "15"], stdout=open(path, "w"), stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return None


def usage_summary(path: Path) -> str:
    """How busy each GPU was, from the samples that `nvidia-smi` wrote."""
    samples: dict[str, list[tuple[float, float]]] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            gpu, busy, memory = (x.strip() for x in line.split(","))
            samples.setdefault(gpu, []).append((float(busy), float(memory)))
        except ValueError:
            continue
    return "GPU use: " + (", ".join(f"GPU {g} {sum(b for b, _ in s) / len(s):.0f}% busy, at most {max(m for _, m in s) / 1024:.1f} GB"
                                    for g, s in sorted(samples.items())) or "not measured")


def progress(runs: Path) -> list[dict]:
    """One line per experiment with its best validation score so far (greedy, for tracking only)."""
    rows = []
    for path in sorted(Path(runs).glob("*/history.json")):
        history = json.loads(path.read_text())
        if history:
            best = max(history, key=lambda h: h["val_cider"])
            rows.append({"run": path.parent.name, "epochs": history[-1]["epoch"], "best epoch": best["epoch"],
                         "val CIDEr (greedy)": round(best["val_cider"], 4), "finished": (path.parent / "finished.json").exists()})
    return rows
