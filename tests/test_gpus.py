"""The queue for several GPUs. The commands are pretend ones, so this needs neither a GPU nor any training."""
import json
from types import SimpleNamespace

import pytest

from captioning import gpus
from captioning.gpus import Job, Scheduler, find_gpus, read_queue, usage_summary


class Pretend:
    """A command that ends after a few looks and then leaves the files that the real one would leave."""

    def __init__(self, effect, code=0, looks=3):
        self.effect, self.code, self.looks, self.stopped = effect, code, looks, False

    def poll(self):
        self.looks -= 1
        if self.looks > 0:
            return None
        if self.effect and self.code == 0:
            self.effect()
        self.effect = None
        return self.code

    def wait(self):
        while self.poll() is None:
            pass

    def terminate(self):
        self.stopped = True


@pytest.fixture()
def queue(world, tmp_path, monkeypatch):
    """Returns a function that works through a queue and reports what was started on which GPU."""
    monkeypatch.setenv("CAPTIONING_POLL", "0")
    monkeypatch.setattr(gpus, "_watch_gpus", lambda path: None)
    folders = SimpleNamespace(data=tmp_path, cache=tmp_path / "features", runs=tmp_path / "runs", load=lambda: world[0])

    def work(lines, codes=None, minutes=None, devices=("0", "1")):
        (tmp_path / "queue.txt").write_text(lines)
        started, messages, processes = [], [], []
        s = Scheduler(folders, tmp_path / "queue.txt", list(devices), minutes, log=messages.append)

        def launch(device, arguments, label):
            command, name = arguments[:2]
            assert device not in s.tasks, "one command per GPU"
            started.append((device, command, name))

            def effect():
                if command == "features":
                    part, parts = map(int, arguments[arguments.index("--part") + 1].split("/"))
                    images = arguments[arguments.index("--train-images") + 1]
                    for path in s._shards(name, None if images == "all" else int(images))[part::parts]:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                if command == "run":
                    job = Job(name, int(arguments[arguments.index("--seed") + 1]))
                    folder = folders.runs / job.run / "predictions"
                    for path in [f"{split}_{search}.json" for split in ("val", "test") for search in job.missing(folders.runs, split)]:
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / path).write_text("[]")
                    (folder.parent / "finished.json").write_text(json.dumps({"epochs": job.config.epochs}))

            processes.append(Pretend(effect, (codes or {}).get(name, 0)))
            return processes[-1]

        s._launch = launch
        return SimpleNamespace(done=s.run(), started=started, log="\n".join(messages), processes=processes, scheduler=s)

    work.folders = folders
    return work


def runs(result):
    return [(device, name) for device, command, name in result.started if command == "run"]


def test_both_gpus_stay_busy_and_a_child_waits_for_its_parent(queue):
    lines = "f1_strong_full\nf2_strong_full_scst\nk2_recipe_30k\ns0_classic\n"
    result = queue(lines)
    assert result.done
    # Both extract the first features together, then each takes the next experiment that can start.
    assert result.started[:2] == [("0", "features", "convnext_base"), ("1", "features", "convnext_base")]
    assert runs(result)[:2] == [("0", "f1_strong_full"), ("1", "k2_recipe_30k")]
    assert {name for _, name in runs(result)} == set(lines.split())
    order = [name for _, name in runs(result)]
    assert order.index("f2_strong_full_scst") > order.index("f1_strong_full")
    # Validation is scored for every experiment, the test split never.
    assert sorted(name for _, command, name in result.started if command == "score") == sorted(lines.split())

    again = queue(lines + "k2_recipe_30k seed=2\n")
    assert again.done and runs(again) == [("0", "k2_recipe_30k")], "finished experiments are skipped"


def test_a_failure_does_not_stop_the_others(queue):
    result = queue("f1_strong_full\nf2_strong_full_scst\nk1_backbone_30k\n", codes={"f1_strong_full": 1})
    assert not result.done
    assert [name for _, name in runs(result)] == ["f1_strong_full", "k1_backbone_30k"]
    assert "f1_strong_full: FAILED" in result.log
    assert "f2_strong_full_scst: not started yet (starts from f1_strong_full, which is not finished)" in result.log


def test_failed_features_leave_out_only_their_experiments(queue):
    result = queue("s0_classic\nk1_backbone_30k\nk2_recipe_30k\nm_resnet_lstm_luong\n", codes={"convnext_base": 1})
    assert not result.done and not any(p.stopped for p in result.processes)
    assert sorted(name for _, name in runs(result)) == ["m_resnet_lstm_luong", "s0_classic"]
    assert "extracting the convnext_base features FAILED" in result.log
    assert "k1_backbone_30k: not started yet (the convnext_base features are missing)" in result.log


def test_time_limit(queue):
    result = queue("k1_backbone_30k\nk2_recipe_30k\n", codes={"k1_backbone_30k": 3}, minutes=600)
    assert not result.done
    assert "k1_backbone_30k: paused at the time limit" in result.log and "FAILED" not in result.log
    late = queue("k1_backbone_30k\n", minutes=gpus.SCORING_MINUTES)
    assert not late.started and "k1_backbone_30k: not started yet" in late.log


def test_old_features_make_room_only_when_nothing_needs_them(queue, monkeypatch):
    cache = queue.folders.cache
    (cache / "resnet50").mkdir(parents=True)
    monkeypatch.setattr(gpus.shutil, "disk_usage", lambda path: SimpleNamespace(free=0 if (cache / "resnet50").exists() else 1e15))
    s = queue("").scheduler
    k1, s0 = Job("k1_backbone_30k"), Job("s0_classic")
    s.tasks["1"] = gpus.Task(Pretend(None), "1", "inceptionv3")
    assert not s._make_room("convnext_base", 30000, [k1, s0]) and (cache / "resnet50").exists()
    assert s._make_room("convnext_base", 30000, [k1]) and not (cache / "resnet50").exists()


def test_limit_on_the_space_for_features(queue, monkeypatch):
    cache = queue.folders.cache
    (cache / "resnet50").mkdir(parents=True)
    (cache / "resnet50" / "train-00000.tfrecord").write_bytes(b"x" * 1000)
    monkeypatch.setattr(gpus.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e15))
    s = queue("").scheduler
    assert s._free() == 1e15
    monkeypatch.setenv("CAPTIONING_CACHE_GB", "15")
    assert s._free() == 15e9 - 1000
    assert s._make_room("convnext_base", 40, []) and (cache / "resnet50").exists()
    monkeypatch.setenv("CAPTIONING_CACHE_GB", "0.000001")
    assert not s._make_room("convnext_base", 40, []) and not (cache / "resnet50").exists()


def test_reading_the_queue(tmp_path, monkeypatch):
    (tmp_path / "q.txt").write_text("# first\nk1_backbone_30k   # a comment\n\ns0_classic seed=2\nk1_backbone_30k\n")
    assert [(j.name, j.seed, j.run) for j in read_queue(tmp_path / "q.txt")] == [
        ("k1_backbone_30k", 1, "k1_backbone_30k"), ("s0_classic", 2, Job("s0_classic", 2).run)]
    assert Job("s0_classic", 2).run != Job("s0_classic").run
    monkeypatch.setenv("CAPTIONING_GPUS", "0,1")
    assert find_gpus() == ["0", "1"]


def test_every_line_of_the_real_queue_can_run():
    path = gpus.CONFIG_DIR / "queue.txt"
    jobs = read_queue(path)
    names = [j.run for j in jobs]
    assert len(names) == len(set(names)) > 15
    for job in jobs:
        assert job.config.encoder in gpus.GRIDS
        parent = job.config.init_from
        assert parent is None or names.index(parent) < names.index(job.run), "the parent comes first"


def test_gpu_use(tmp_path):
    (tmp_path / "use.csv").write_text("0, 90, 1024\n1, 50, 2048\n0, 100, 3072\n[N/A], broken\n")
    assert usage_summary(tmp_path / "use.csv") == "GPU use: GPU 0 95% busy, at most 3.0 GB, GPU 1 50% busy, at most 2.0 GB"
    assert usage_summary(tmp_path / "none.csv") == "GPU use: not measured"
