import json
import shutil

import numpy as np
import pytest

from captioning.cli import main
from captioning.failures import analyse, label_caption
from captioning.heatmaps import attention_to_image, join_words
from captioning.metrics import official_scores
from captioning.report import collect, markdown

needs_java = pytest.mark.skipif(not shutil.which("java"), reason="Java is not installed")


@pytest.mark.parametrize("width, height", [(640, 360), (300, 500)])
def test_attention_lands_on_the_right_part_of_the_photo(width, height):
    for row, col in ((0, 0), (2, 5), (6, 3)):
        alpha = np.full((7, 7), 0.01)
        alpha[row, col] = 1.0
        heat = attention_to_image(alpha.reshape(-1), width, height)
        assert heat.shape == (height, width) and heat.max() == 1 and heat.min() == 0
        ys, xs = np.nonzero(heat > 0.95)
        assert abs(ys.mean() / height - (row + 0.5) / 7) < 0.04 and abs(xs.mean() / width - (col + 0.5) / 7) < 0.04


def test_flat_attention_gives_an_empty_map():
    assert attention_to_image(np.full(49, 1 / 49), 50, 40).max() == 0


def test_join_words():
    assert join_words("a man 's dog ca n't sit".split()) == "a man's dog can't sit"


def test_failure_labels():
    refs = ["A red bus parked on a street", "a red bus on the road", "the red double decker bus", "a bus"]
    assert label_caption("a red bus on a street".split(), refs) == []
    assert label_caption("a blue bus on a street".split(), refs) == ["wrong_colour"]
    assert "nothing_shared" in label_caption("a cat on a bed".split(), refs)
    assert "missed_subject" in label_caption("a street".split(), refs)
    assert "cut_off" in label_caption("a red bus on a".split(), refs)
    assert "repeats" in label_caption("a bus next to a bus".split(), refs)
    assert "wrong_count" in label_caption("two dogs".split(), ["three dogs", "three dogs run"])


def test_failure_summary_orders_by_score():
    captions = {1: ["a", "cat"], 2: ["a", "bus"]}
    result = analyse(captions, {1: ["a dog"], 2: ["a bus"]}, {1: 0.0, 2: 2.0})
    assert result["worst"][0] == 1 and result["labels"]["nothing_shared"]["examples"] == [1]


@needs_java
def test_official_scores_reach_the_top_for_perfect_captions():
    refs = {1: ["A man rides a brown horse."], 2: ["Two dogs run on the beach today"], 3: ["a plate of food on a table"]}
    scores, each = official_scores(refs, {i: r[0] for i, r in refs.items()})
    assert scores["BLEU-4"] == pytest.approx(1, abs=1e-3) and scores["CIDEr"] == pytest.approx(10, abs=1e-2)
    assert set(each) == set(refs)
    with pytest.raises(ValueError, match="cover"):
        official_scores(refs, {1: "a man"})


def _metric(runs, run, experiment, seed, cider, compare_to=None, split_hash="x"):
    folder = runs / run / "metrics"
    folder.mkdir(parents=True)
    (folder / "val_beam5.json").write_text(json.dumps({
        "experiment": experiment, "seed": seed, "stage": experiment, "compare_to": compare_to, "search_name": "beam5",
        "split_hash": split_hash, "images": 5000, "scores": {"BLEU-4": 0.3, "CIDEr": cider}}))


def test_report_merges_seeds_and_compares_with_the_named_experiment(tmp_path):
    _metric(tmp_path, "s0", "s0", 1, 0.90)
    _metric(tmp_path, "s0_seed2", "s0", 2, 0.94)
    _metric(tmp_path, "s1", "s1", 1, 1.00, "s0")
    _metric(tmp_path, "s2", "s2", 1, 1.10, "s0")
    text = markdown(collect(tmp_path, "val"), "val")
    assert "0.9200 ± 0.0283" in text and "+0.0800 | s0" in text and "+0.1800 | s0" in text
    assert "No scored results" in markdown(collect(tmp_path, "test"), "test")
    _metric(tmp_path, "s3", "s3", 1, 1.2, "s0", split_hash="other")
    with pytest.raises(ValueError, match="different data splits"):
        collect(tmp_path, "val")


@needs_java
def test_command_line_from_training_to_report(world, tmp_path, monkeypatch, capsys):
    data, root = world
    shutil.copytree(root / "data", tmp_path / "data" / "captions")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text(
        "stage: 0. Toy\nencoder: toy\ntrain_images: null\nbatch_images: 8\nunits: 48\nembed_dim: 24\n"
        "attention_dim: 16\nlearning_rate: 0.005\ndropout: 0.0\nepochs: 12\n")
    monkeypatch.setattr("captioning.cli._ensure_features", lambda *a: None)
    base = ["--data", str(tmp_path / "data"), "--cache", str(root / "features"), "--runs", str(tmp_path / "runs"),
            "--configs", str(tmp_path / "configs")]
    with pytest.raises(SystemExit) as done:
        main([*base, "train", "a"])
    assert done.value.code == 0
    main([*base, "train", "a"])
    assert "already finished" in capsys.readouterr().out
    main([*base, "predict", "a"])
    main([*base, "score"])
    main([*base, "failures", "a"])
    main([*base, "report"])
    assert "| 0. Toy | beam5 | 1 |" in capsys.readouterr().out
    quick = max(h.get("val_cider") for h in json.loads((tmp_path / "runs/a/history.json").read_text()))
    official = json.loads((tmp_path / "runs/a/metrics/val_greedy.json").read_text())["scores"]["CIDEr"]
    assert official == pytest.approx(quick, abs=1e-3), "the training score must equal the official one"
    main([*base[:4], "--runs", str(tmp_path / "new"), *base[6:], "restore", str(tmp_path / "runs")])
    assert (tmp_path / "new/a/best.npz").exists()
