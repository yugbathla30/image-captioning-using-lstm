import json
import shutil

import numpy as np
import pytest
from conftest import TORCH

from captioning.cider import CiderD
from captioning.config import Config, load_config
from captioning.dataset import SEQ_LEN, CaptionData, prepare_captions
from captioning.images import ImageSource
from captioning.records import parse_example, read_records
from captioning.text import BOS, EOS, PAD, tokenize


@pytest.mark.parametrize("caption, words", [
    ("A man's dog can't sit, OK?", "a man 's dog ca n't sit ok"),
    ("Two T-shirts & a 10:30 clock.", "two t-shirts & a 10:30 clock"),
    ("Mr. Smith isn\u2019t at the U.S. gate", "mr. smith is n't at the u.s. gate"),
    ("It cannot fly -- really...", "it can not fly really"),
])
def test_tokenizer(caption, words):
    assert tokenize(caption) == words.split()


def test_split_has_no_overlap_and_restval_is_training(world):
    data, _ = world
    train, val, test = (set(data.splits[s]) for s in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)
    assert (len(train), len(val), len(test)) == (64, 16, 16)
    assert list(data.rows("val")) == list(range(64, 80))
    assert [int(data.coco_ids[r]) for r in data.rows("test")] == data.splits["test"]


def test_split_is_reproducible(world, tmp_path):
    data, root = world
    prepare_captions(root / "dataset_coco.json", tmp_path, min_count=2, expected_sizes=None)
    assert CaptionData.load(tmp_path).splits == data.splits


def test_wrong_split_sizes_are_rejected(world, tmp_path):
    with pytest.raises(ValueError, match="Karpathy"):
        prepare_captions(world[1] / "dataset_coco.json", tmp_path)


def test_long_captions_get_no_end_token(tmp_path):
    images = [{"cocoid": i, "split": s, "sentences": [{"raw": " ".join(["word"] * n)}]}
              for i, (s, n) in enumerate([("train", 20), ("train", 25), ("val", 3), ("test", 3)])]
    (tmp_path / "k.json").write_text(json.dumps({"images": images}))
    prepare_captions(tmp_path / "k.json", tmp_path / "d", min_count=1, expected_sizes=None)
    data = CaptionData.load(tmp_path / "d")
    ends = {int(i): EOS in data.table[r, 0] for r, i in enumerate(data.coco_ids)}
    assert ends == {0: True, 1: False, 2: True, 3: True}
    assert data.table.shape[2] == SEQ_LEN + 1


def _epoch(data, root, cfg, epoch):
    if TORCH:
        from captioning.torch_engine import train_batches

        batches = list(train_batches(data, root / "features", cfg, epoch))
    else:
        from captioning.tf_engine import train_dataset

        ds, _ = train_dataset(data, root / "features", cfg, epoch)
        batches = [(x.numpy(), c.numpy(), r.numpy()) for x, c, r in ds]
    return [np.concatenate(p) for p in zip(*batches)]


def test_training_batches_pair_features_with_their_own_captions(world):
    data, root = world
    cfg = Config(name="t", encoder="toy", train_images=None, batch_images=8)
    x, captions, rows = _epoch(data, root, cfg, 0)
    assert sorted(rows) == list(range(64))
    for features, caps, r in zip(x, captions, rows):
        noun = "dog cat horse bird train boat pizza clock".split()[features[1, :8].argmax()]
        allowed = {tuple(c) for c in data.table[r, : data.counts[r]]}
        assert len({tuple(c) for c in caps}) == 5
        for c in caps:
            assert c[0] == BOS and tuple(c) in allowed and noun in data.vocab.decode(c)


def test_epochs_differ_but_repeat_exactly(world):
    data, root = world
    cfg = Config(name="t", encoder="toy", train_images=None, batch_images=8)
    first, again, second = (_epoch(data, root, cfg, e) for e in (0, 0, 1))
    assert all((a == b).all() for a, b in zip(first, again))
    assert (first[2] != second[2]).any()


def test_subset_is_nested_and_respected(world):
    data, root = world
    cfg = Config(name="t", encoder="toy", train_images=24, batch_images=8)
    assert sorted(_epoch(data, root, cfg, 0)[2]) == list(range(24))


@pytest.mark.skipif(TORCH, reason="TensorFlow input pipeline")
def test_eval_dataset_covers_every_row_once(world):
    from captioning.tf_engine import eval_dataset

    data, root = world
    rows = np.concatenate([r.numpy() for _, r in eval_dataset(data, root / "features", "toy", "val", 7)])
    assert list(rows[rows >= 0]) == list(data.rows("val")) and (rows < 0).sum() == 5


@pytest.mark.skipif(TORCH, reason="writes the files with TensorFlow")
def test_records_are_read_correctly_without_tensorflow(photos, tmp_path):
    import cv2
    import tensorflow as tf

    from captioning.images import _convert

    source, path = ImageSource([photos]), tmp_path / "val-00000.tfrecord"
    with tf.io.TFRecordWriter(str(path)) as w:
        for row, coco_id in ((40_000, 1), (40_001, 102)):
            w.write(_convert(source, row, coco_id))
    official = [tf.train.Example.FromString(r.numpy()).features.feature for r in tf.data.TFRecordDataset(str(path))]
    mine = [parse_example(r) for r in read_records(path)]
    assert [(m["row"], m["coco_id"], m["height"], m["width"]) for m in mine] == [(40_000, 1, 60, 90), (40_001, 102, 120, 50)]
    for m, o in zip(mine, official):
        assert m["jpeg"] == o["jpeg"].bytes_list.value[0]
        assert cv2.imdecode(np.frombuffer(m["jpeg"], np.uint8), cv2.IMREAD_COLOR).shape == (384, 384, 3)
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises(ValueError, match="incomplete"):
        list(read_records(path))


def test_image_source_reads_folders_and_zips(photos, tmp_path):
    zipped = shutil.make_archive(str(tmp_path / "train2017"), "zip", photos, "train2017")
    folders, archive = ImageSource([photos]), ImageSource([zipped])
    assert folders.read(1) == archive.read(1) == (photos / "train2017" / "000000000001.jpg").read_bytes()
    assert folders.read(101) == (photos / "val2014" / "COCO_val2014_000000000101.jpg").read_bytes()
    with pytest.raises(FileNotFoundError):
        folders.read(999)


def test_cider_matches_official():
    from pycocoevalcap.cider.cider import Cider

    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(12)]
    say = lambda: " ".join(rng.choice(words, rng.integers(0, 12)))
    refs = {i: [say() + " w0" for _ in range(rng.integers(3, 7))] for i in range(40)}
    hyps = {i: [say()] for i in refs}
    _, official = Cider().compute_score(refs, hyps)
    mine = CiderD({i: [r.split() for r in v] for i, v in refs.items()}, cache=False)
    np.testing.assert_allclose([mine.score(i, hyps[i][0].split()) for i in refs], official, atol=1e-9)


def test_configs_load_and_reject_typos(tmp_path):
    (tmp_path / "a.yaml").write_text("units: 64\n")
    (tmp_path / "b.yaml").write_text("extends: a\ndropout: 0.1\n")
    cfg = load_config("b", tmp_path, seed=3)
    assert (cfg.units, cfg.dropout, cfg.run_name) == (64, 0.1, "b_seed3")
    (tmp_path / "c.yaml").write_text("lerning_rate: 1\n")
    with pytest.raises(ValueError, match="lerning_rate"):
        load_config("c", tmp_path)


@pytest.mark.skipif(not TORCH, reason="PyTorch input pipeline")
@pytest.mark.parametrize("count,batch", [(64, 8), (2500, 64), (3100, 64), (1030, 1000), (33, 32)])
def test_block_shuffle_uses_every_image_once(count, batch):
    from captioning.torch_engine import _shuffled_features, _shuffled_windows

    class Store:
        first = 10

        def read(self, rows):
            return np.asarray(rows, np.float32)[:, None]  # the "feature" of a row is its number

    epochs = []
    for seed in (1, 1, 2):
        windows = _shuffled_windows(count, np.random.default_rng(seed))
        batches = list(_shuffled_features(Store(), windows, batch))
        assert len(batches) == count // batch and all(len(r) == batch for r, _ in batches)
        rows = np.concatenate([r for r, _ in batches])
        assert len(set(rows)) == len(rows) and set(rows) <= set(range(count))
        np.testing.assert_array_equal(np.concatenate([f for _, f in batches])[:, 0], rows + 10)
        epochs.append(rows)
    assert (epochs[0] == epochs[1]).all() and (epochs[0] != epochs[2]).any()


@pytest.mark.skipif(not TORCH, reason="PyTorch input pipeline")
def test_feature_reads_match_the_files(monkeypatch, tmp_path):
    from captioning import torch_engine
    from captioning.torch_engine import FeatureStore

    everything = np.random.default_rng(0).normal(size=(2300, 3, 5)).astype(np.float16)
    (tmp_path / "toy").mkdir()
    for i in range(3):
        np.save(tmp_path / "toy" / f"train-{i:05d}.npy", everything[i * 1000:(i + 1) * 1000])
    monkeypatch.setattr(torch_engine, "feature_dir", lambda root, name: root / name)
    monkeypatch.setattr(torch_engine, "shard_rows", lambda *a: [0, 1, 2])

    class Data:
        def rows(self, split, limit):
            return range(500, 2800)

    store = FeatureStore(Data(), tmp_path, "toy", "train", None)
    for rows in ([0], [2299], range(2300), range(990, 1010), [5, 6, 7, 1999, 2000, 3, 2, 1], np.random.default_rng(1).permutation(2300)):
        np.testing.assert_array_equal(store.read(500 + np.asarray(rows)), everything[np.asarray(rows)])
