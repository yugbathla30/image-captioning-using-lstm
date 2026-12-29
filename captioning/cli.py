"""Command line: `python -m captioning <command>`.

Folders come from options or environment variables:

    --data   CAPTIONING_DATA    split, vocabulary and image TFRecords (made once, keep)
    --cache  CAPTIONING_CACHE   extracted features (large, can always be remade)
    --runs   CAPTIONING_RUNS    checkpoints, predictions, metrics and reports (keep)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


class Folders:
    def __init__(self, args: argparse.Namespace):
        self.data, self.cache, self.runs = Path(args.data), Path(args.cache), Path(args.runs)
        self.captions, self.images = self.data / "captions", self.data / "images"

    def load(self):
        from .dataset import CaptionData

        return CaptionData.load(self.captions)


# Data --------------------------------------------------------------------------------------------

def cmd_prepare(args, folders: Folders) -> None:
    from .dataset import KARPATHY_SIZES, prepare_captions

    summary = prepare_captions(args.karpathy, folders.captions,
                               expected_sizes=None if args.any_size else KARPATHY_SIZES)
    log(f"split and vocabulary ready: {json.dumps(summary)}")


def cmd_images(args, folders: Folders) -> None:
    from .images import ImageSource, convert_images

    convert_images(folders.load(), ImageSource(args.source), folders.images, _count(args.train_images), log=log)


def _count(text: str) -> int | None:
    return None if text == "all" else int(text)


def _make_room(folders: Folders, encoder: str, images: int) -> None:
    """Delete other backbones' features when the disk is too small for this one's."""
    from .encoders import BACKBONES

    spec = BACKBONES[encoder]
    # On your own computer, CAPTIONING_RESERVE_GB keeps that much of the disk free.
    needed = images * spec.regions * spec.dim * 2 * 1.02 + 1e9 * float(os.environ.get("CAPTIONING_RESERVE_GB", 0))
    here = folders.cache / encoder
    have = sum(f.stat().st_size for f in here.glob("*-*.*")) if here.exists() else 0
    folders.cache.mkdir(parents=True, exist_ok=True)
    others = [d for d in folders.cache.iterdir() if d.is_dir() and d.name in BACKBONES and d.name != encoder]
    while others and shutil.disk_usage(folders.cache).free < needed - have:
        old = others.pop()
        log(f"removing cached {old.name} features to make room (they can be extracted again)")
        shutil.rmtree(old)
    free = shutil.disk_usage(folders.cache).free
    if free < needed - have:
        raise SystemExit(f"{encoder} features need {needed / 1e9:.0f} GB but {folders.cache} has {free / 1e9:.0f} GB free. "
                         "Use fewer training images or a backbone with smaller features.")


def _ensure_features(folders: Folders, data, encoder: str, train_images: int | None, engine, weights: str | None) -> None:
    from .encoders import extract_features, missing_shards
    from .images import SHARD_ROWS, shard_rows

    if not missing_shards(data, folders.images, folders.cache, encoder, engine.suffix, train_images):
        return
    images = sum(len(shard_rows(data, s, n)) for s, n in (("train", train_images), ("val", None), ("test", None))) * SHARD_ROWS
    _make_room(folders, encoder, images)
    extract_features(data, folders.images, folders.cache, encoder, engine, train_images, weights, log=log)


# Training and evaluation -------------------------------------------------------------------------

def _config(args, name: str):
    from .config import load_config

    return load_config(name, args.configs, seed=args.seed, init_from=getattr(args, "init_from", None))


def cmd_train(args, folders: Folders) -> None:
    if len(args.names) > 1:
        return _train_queue(args)
    from .backend import detect_engine
    from .gpus import is_finished
    from .train import Trainer

    cfg = _config(args, args.names[0])
    if is_finished(cfg, folders.runs):
        log(f"{cfg.run_name}: already finished")
        return
    engine = detect_engine()
    log(f"{cfg.run_name} on {engine.hardware}: {cfg.stage or cfg.description}")
    data = folders.load()
    began = time.time()
    _ensure_features(folders, data, cfg.encoder, cfg.train_images, engine, args.encoder_weights)
    left = args.max_minutes - (time.time() - began) / 60 if args.max_minutes else None
    if left is not None and left <= 0:
        log(f"{cfg.run_name}: the time budget went to feature extraction; run again to train")
        raise SystemExit(3)
    status = Trainer(cfg, data, folders.cache, folders.runs, engine, log, args.save_minutes).fit(left)
    if status == "finished" and args.drop_state:
        (folders.runs / cfg.run_name / "last.npz").unlink(missing_ok=True)
    raise SystemExit(0 if status == "finished" else 3)


def cmd_features(args, folders: Folders) -> None:
    from .backend import detect_engine
    from .encoders import extract_features

    part, parts = map(int, args.part.split("/"))
    extract_features(folders.load(), folders.images, folders.cache, args.encoder, detect_engine(), _count(args.train_images),
                     args.encoder_weights, log=log, part=(part, parts))


def cmd_run(args, folders: Folders) -> None:
    """One experiment from start to finish: train, choose the beam search on validation, write the captions."""
    import keras

    from .backend import detect_engine
    from .gpus import Job, is_finished
    from .train import Trainer

    job = Job(args.name, args.seed or 1, Path(args.configs))
    cfg, data, engine = job.config, folders.load(), detect_engine()
    if not is_finished(cfg, folders.runs):
        log(f"{cfg.run_name} on {engine.hardware}: {cfg.stage or cfg.description}")
        _ensure_features(folders, data, cfg.encoder, cfg.train_images, engine, args.encoder_weights)
        if Trainer(cfg, data, folders.cache, folders.runs, engine, log).fit(args.max_minutes) != "finished":
            raise SystemExit(3)
    (folders.runs / cfg.run_name / "last.npz").unlink(missing_ok=True)  # only needed to resume training
    keras.backend.clear_session()
    _write_captions(folders, job, data, engine, args.encoder_weights)


def _write_captions(folders: Folders, job, data, engine, weights: str | None) -> None:
    """Captions of the validation and test split. The test captions are not scored here, see `score`."""
    from .train import SplitDecoder, load_run

    if job.done(folders.runs):
        return
    cfg, model, meta = load_run(folders.runs / job.run, data, engine)
    _ensure_features(folders, data, cfg.encoder, 0, engine, weights)
    decode = SplitDecoder(model, data, folders.cache, cfg, engine)
    if "tuned" in job.missing(folders.runs, "val") and not (folders.runs / job.run / "search.json").exists():
        _tune(folders, job.run, data, decode, None)
    for split in ("val", "test"):
        for search in job.missing(folders.runs, split):
            _predict(folders, job.run, cfg, decode, meta, split, search)


def cmd_bench(args, folders: Folders) -> None:
    from . import bench
    from .backend import detect_engine
    from .config import load_config

    data, engine = folders.load(), detect_engine()
    for encoder in args.encoders:
        result = bench.time_encoder(encoder, folders.images, engine, args.encoder_weights, log)
        log(f"{encoder}: {json.dumps(result)}")
        bench.write(args.out, encoder, result)
    for name in args.experiments:
        result = bench.time_experiment(load_config(name, args.configs), data, engine, args.steps)
        log(f"{name}: {json.dumps(result)}")
        bench.write(args.out, name, result)


def cmd_queue(args, folders: Folders) -> None:
    from .gpus import Scheduler, find_gpus, progress

    devices = ["tpu"] if args.tpu else find_gpus()
    if not devices:
        raise SystemExit("No GPU found. On Kaggle, choose Accelerator > GPU T4 x2.")
    log(f"{len(devices)} device(s): {', '.join(devices)}")
    done = Scheduler(folders, args.file, devices, args.minutes, args.configs, args.encoder_weights, log).run()
    for row in progress(folders.runs):
        log("  ".join(f"{k} {v}" for k, v in row.items()))
    log("Everything in the queue is finished." if done else "Not everything is finished. The next session continues here.")


def _train_queue(args) -> None:
    """Several experiments, each in its own process so that memory and the TPU are released."""
    began = time.time()
    for name in args.names:
        command = [sys.executable, "-m", "captioning", "--data", args.data, "--cache", args.cache, "--runs", args.runs,
                   "--configs", str(args.configs), "train", name, "--encoder-weights", args.encoder_weights or "none"]
        command += ["--save-minutes", str(args.save_minutes)] + (["--drop-state"] if args.drop_state else [])
        if args.seed:
            command += ["--seed", str(args.seed)]
        if args.max_minutes:
            left = args.max_minutes - (time.time() - began) / 60
            if left < 5:
                log("time budget used up; the remaining experiments wait for the next session")
                return
            command += ["--max-minutes", f"{left:.1f}"]
        code = subprocess.run(command).returncode
        if code == 3:
            return
        if code:
            raise SystemExit(f"{name} failed with exit code {code}")


def _open_run(args, folders: Folders):
    from .backend import detect_engine
    from .train import SplitDecoder, load_run

    data, engine = folders.load(), detect_engine()
    cfg, model, meta = load_run(folders.runs / args.name, data, engine)
    _ensure_features(folders, data, cfg.encoder, 0, engine, args.encoder_weights)
    return data, cfg, SplitDecoder(model, data, folders.cache, cfg, engine), meta


def cmd_tune(args, folders: Folders) -> None:
    data, _, decode, _ = _open_run(args, folders)
    _tune(folders, args.name, data, decode, args.limit)


def _tune(folders: Folders, run: str, data, decode, limit: int | None) -> None:
    from .train import quick_scorer
    from .tuning import tune_search

    log(f"{run}: tuning the search on validation")
    best, table = tune_search(decode, quick_scorer(data, "val"), limit, log)
    (folders.runs / run / "search.json").write_text(json.dumps({"best": best.to_dict(), "tried": table}, indent=1))
    log(f"{run}: best search is {best.label}")


def _settings(folders: Folders, run: str, name: str):
    from .search import BEAM5, GREEDY, SearchSettings

    if name != "tuned":
        return {"greedy": GREEDY, "beam5": BEAM5}[name]
    path = folders.runs / run / "search.json"
    if not path.exists():
        raise SystemExit(f"Run 'tune {run}' before predicting with the tuned search.")
    return SearchSettings(**json.loads(path.read_text())["best"])


def cmd_predict(args, folders: Folders) -> None:
    _, cfg, decode, meta = _open_run(args, folders)
    for name in args.search:
        _predict(folders, args.name, cfg, decode, meta, args.split, name)


def _predict(folders: Folders, run: str, cfg, decode, meta: dict, split: str, search: str) -> None:
    settings = _settings(folders, run, search)
    t = time.time()
    captions = decode(split, settings)
    out = folders.runs / run / "predictions"
    out.mkdir(exist_ok=True)
    (out / f"{split}_{search}.json").write_text(json.dumps({
        "experiment": cfg.name, "seed": cfg.seed, "stage": cfg.stage, "compare_to": cfg.compare_to, "split": split,
        "search_name": search, "search": settings.to_dict(), "epoch": meta["epoch"], "split_hash": meta["split_hash"],
        "captions": {str(i): " ".join(c["words"]) for i, c in captions.items()}}))
    log(f"{run}: {len(captions)} {split} captions with {settings.label} in {time.time() - t:.0f}s")


def cmd_score(args, folders: Folders) -> None:
    """Official metrics for every prediction file that has none yet."""
    from .metrics import official_scores

    data = folders.load()
    for path in sorted(folders.runs.glob(f"*/predictions/{args.split or '*'}_*.json")):
        run = path.parent.parent
        target = run / "metrics" / path.name
        if (args.names and run.name not in args.names) or (
                target.exists() and target.stat().st_mtime >= path.stat().st_mtime and not args.again):
            continue
        p = json.loads(path.read_text())
        if p["split_hash"] != data.summary["split_hash"]:
            raise SystemExit(f"{path} belongs to a different data split.")
        captions = {int(i): c for i, c in p.pop("captions").items()}
        scores, per_image = official_scores(data.references(p["split"]), captions, args.spice)
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps({**p, "images": len(captions), "scores": scores,
                                      "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      "scorer": "pycocoevalcap"}, indent=1))
        (run / "metrics" / f"{path.stem}_per_image.txt").write_text(
            "\n".join(f"{i} {s:.4f}" for i, s in per_image.items()))
        log(f"{run.name} {p['split']} {p['search_name']}: " + "  ".join(f"{k} {v:.4f}" for k, v in scores.items()))


def cmd_report(args, folders: Folders) -> None:
    from .report import write_report

    print(write_report(folders.runs, folders.runs / "reports"))


def cmd_heatmaps(args, folders: Folders) -> None:
    from .heatmaps import draw_caption, load_stored_image, save_overlay

    data, cfg, decode, _ = _open_run(args, folders)
    ids = args.ids or data.splits[args.split][:: max(1, len(data.splits[args.split]) // args.count)][: args.count]
    captions = decode(args.split, _settings(folders, args.name, args.search), with_attention=True)
    out = folders.runs / args.name / "heatmaps"
    out.mkdir(exist_ok=True)
    for i in ids:
        image, c = load_stored_image(data, folders.images, i), captions[i]
        draw_caption(image, c["words"], c["alpha"], out / f"{i}.png")
        save_overlay(image, c["words"], c["alpha"], i, out / f"{i}.npz")
        log(f"{i}: {' '.join(c['words'])}")


def cmd_failures(args, folders: Folders) -> None:
    from .failures import analyse, to_markdown

    run, stem = folders.runs / args.name, f"{args.split}_{args.search}"
    scores = run / "metrics" / f"{stem}_per_image.txt"
    if not scores.exists():
        raise SystemExit(f"Run 'predict {args.name}' and 'score' first.")
    cider = {int(i): float(s) for i, s in (line.split() for line in scores.read_text().splitlines())}
    captions = {int(i): c.split() for i, c in
                json.loads((run / "predictions" / f"{stem}.json").read_text())["captions"].items()}
    references = folders.load().references(args.split)
    result = analyse(captions, references, cider)
    (run / f"failures_{stem}.md").write_text(to_markdown(args.name, result, captions, references, cider))
    for name, row in result["labels"].items():
        log(f"{name:<15} {100 * row['share']:5.1f}%  {row['meaning']}")
    log(f"written to {run / f'failures_{stem}.md'}")


def cmd_export(args, folders: Folders) -> None:
    from .backend import NAME
    from .export import export_app

    if NAME != "torch":
        raise SystemExit("Run this with KERAS_BACKEND=torch.")
    weights = dict(pair.split("=", 1) for pair in args.encoder_files)
    export_app(folders.runs, folders.load(), args.out, weights, log, args.names)


def cmd_restore(args, folders: Folders) -> None:
    """Copy runs from earlier sessions (attached Kaggle outputs) unless a newer copy is here."""
    folders.runs.mkdir(parents=True, exist_ok=True)
    found = []
    for folder, subfolders, files in os.walk(args.source):
        subfolders[:] = [f for f in subfolders if not re.fullmatch(r"(train|val|test)20\d\d", f)]  # listing COCO's photos is slow
        if {"config.yaml", "history.json"} <= set(files):
            found.append(Path(folder))
    for old in sorted(found):
        new = folders.runs / old.name
        epochs = [len(json.loads((d / "history.json").read_text())) if (d / "history.json").exists() else -1 for d in (old, new)]
        if epochs[0] > epochs[1]:
            shutil.copytree(old, new, dirs_exist_ok=True)
            log(f"restored {old.name} after {epochs[0]} epochs")


# Parser ------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    from .config import CONFIG_DIR

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    env = os.environ.get
    p = argparse.ArgumentParser(prog="captioning", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=env("CAPTIONING_DATA", "data"))
    p.add_argument("--cache", default=env("CAPTIONING_CACHE", "cache"))
    p.add_argument("--runs", default=env("CAPTIONING_RUNS", "runs"))
    p.add_argument("--configs", default=CONFIG_DIR)
    commands = p.add_subparsers(dest="command", required=True)

    def add(name: str, function, text: str) -> argparse.ArgumentParser:
        c = commands.add_parser(name, help=text)
        c.set_defaults(run=function)
        return c

    def encoder_weights(c) -> None:
        c.add_argument("--encoder-weights", default="imagenet", type=lambda s: None if s == "none" else s,
                       help="'imagenet', a weights file, or 'none' for tests")

    c = add("prepare", cmd_prepare, "make the fixed split and vocabulary")
    c.add_argument("--karpathy", required=True, help="path to dataset_coco.json")
    c.add_argument("--any-size", action="store_true", help="accept a split that is not the full Karpathy one (tests)")
    c = add("images", cmd_images, "convert COCO photos to TFRecords")
    c.add_argument("--source", nargs="+", required=True, help="COCO zip files or folders")
    c.add_argument("--train-images", default="30000", help="a number, or 'all'")
    c = add("train", cmd_train, "train one or more experiments, resuming where they stopped")
    c.add_argument("names", nargs="+")
    c.add_argument("--seed", type=int)
    c.add_argument("--init-from", help="override the run that supplies the starting weights")
    c.add_argument("--max-minutes", type=float, help="stop cleanly before the session ends")
    c.add_argument("--save-minutes", type=float, default=0.0, help="shortest time between saves (0: every epoch)")
    c.add_argument("--drop-state", action="store_true", help="delete the resume file of finished runs to save space")
    encoder_weights(c)
    c = add("queue", cmd_queue, "work through a queue of experiments, one per GPU at the same time")
    c.add_argument("file", type=Path)
    c.add_argument("--minutes", type=float, help="stop cleanly before the session ends")
    c.add_argument("--tpu", action="store_true", help="run them one after another on a TPU")
    encoder_weights(c)
    c = add("run", cmd_run, "one experiment from training to captions (what `queue` starts on each GPU)")
    c.add_argument("name")
    c.add_argument("--seed", type=int)
    c.add_argument("--max-minutes", type=float)
    encoder_weights(c)
    c = add("features", cmd_features, "extract image features")
    c.add_argument("encoder")
    c.add_argument("--train-images", default="30000", help="a number, or 'all'")
    c.add_argument("--part", default="0/1", help="i/n: do every n-th file, so that n GPUs share the work")
    encoder_weights(c)
    c = add("bench", cmd_bench, "time training steps and feature extraction on this machine")
    c.add_argument("--experiments", nargs="*", default=[])
    c.add_argument("--encoders", nargs="*", default=[])
    c.add_argument("--steps", type=int, default=30)
    c.add_argument("--out", type=Path, required=True)
    encoder_weights(c)
    c = add("tune", cmd_tune, "choose beam-search settings on validation")
    c.add_argument("name")
    c.add_argument("--limit", type=int, help="use only the first N validation images")
    encoder_weights(c)
    c = add("predict", cmd_predict, "write captions for a split")
    c.add_argument("name")
    c.add_argument("--split", choices=["val", "test"], default="val")
    c.add_argument("--search", nargs="+", choices=["greedy", "beam5", "tuned"], default=["greedy", "beam5"])
    encoder_weights(c)
    c = add("score", cmd_score, "official COCO metrics for all new predictions")
    c.add_argument("names", nargs="*")
    c.add_argument("--spice", action="store_true")
    c.add_argument("--again", action="store_true", help="score files that already have metrics")
    c.add_argument("--split", choices=["val", "test"], help="score only this split; the test split belongs at the very end")
    add("report", cmd_report, "ablation table from measured metrics")
    for name, function, text in (("heatmaps", cmd_heatmaps, "attention maps per word"),
                                 ("failures", cmd_failures, "what goes wrong, with examples")):
        c = add(name, function, text)
        c.add_argument("name")
        c.add_argument("--split", choices=["val", "test"], default="val")
        c.add_argument("--search", choices=["greedy", "beam5", "tuned"], default="beam5")
        if name == "heatmaps":
            c.add_argument("--count", type=int, default=8)
            c.add_argument("--ids", type=int, nargs="+", help="specific COCO image ids")
            encoder_weights(c)
    c = add("export", cmd_export, "ONNX models and their scores for the web app (needs KERAS_BACKEND=torch)")
    c.add_argument("out", type=Path)
    c.add_argument("--names", nargs="*", help="only these runs")
    c.add_argument("--encoder-files", nargs="*", default=[], metavar="NAME=FILE", help="local weight files instead of a download")
    c = add("restore", cmd_restore, "copy runs from an earlier session")
    c.add_argument("source")

    args = p.parse_args(argv)
    args.run(args, Folders(args))
