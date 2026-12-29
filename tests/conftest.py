import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import json

import cv2
import numpy as np
import pytest

# The suite runs once per backend: KERAS_BACKEND=tensorflow (default) or torch.
TORCH = os.environ["KERAS_BACKEND"] == "torch"
if not TORCH:
    import tensorflow as tf

    # Two virtual devices, so multi-replica training can be checked without special hardware.
    _cpu = tf.config.list_physical_devices("CPU")[0]
    tf.config.set_logical_device_configuration(_cpu, [tf.config.LogicalDeviceConfiguration()] * 2)

    # Each waiting cross-device sum holds a thread, so two devices on a small machine need spare ones.
    tf.config.threading.set_inter_op_parallelism_threads(16)

from captioning import encoders
from captioning.dataset import CaptionData, prepare_captions
from captioning.images import shard_path, shard_rows

NOUNS = ["dog", "cat", "horse", "bird", "train", "boat", "pizza", "clock"]
PLACES = ["grass", "beach", "street", "table"]


def write_features(folder, split, shard, rows, features):
    if TORCH:
        np.save(shard_path(folder, split, shard, ".npy"), np.stack(features))
        return
    with tf.io.TFRecordWriter(str(shard_path(folder, split, shard))) as w:
        for r, x in zip(rows, features):
            w.write(tf.train.Example(features=tf.train.Features(feature={
                "row": tf.train.Feature(int64_list=tf.train.Int64List(value=[r])),
                "x": tf.train.Feature(bytes_list=tf.train.BytesList(value=[x.tobytes()]))})).SerializeToString())


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """A tiny caption world whose features really determine the caption."""
    root = tmp_path_factory.mktemp("world")
    rng = np.random.default_rng(0)
    images = []
    for i in range(96):
        noun, place = NOUNS[i % 8], PLACES[(i // 8) % 4]
        caps = [f"A {noun} on the {place}.", f"The {noun} is near a {place}.", f"There is a {noun} at the {place}!",
                f"One {noun}, on a {place}", f"A {noun} by the {place}."] + (["A small " + noun] if i % 5 == 0 else [])
        split = "val" if 64 <= i < 80 else "test" if i >= 80 else ("restval" if i % 3 == 0 else "train")
        images.append({"cocoid": 1000 + i, "split": split, "sentences": [{"raw": c} for c in caps]})
    (root / "dataset_coco.json").write_text(json.dumps({"images": images}))
    prepare_captions(root / "dataset_coco.json", root / "data", min_count=2, expected_sizes=None)
    data = CaptionData.load(root / "data")

    # A stand-in backbone with a small grid: feature 0-7 marks the noun, 8-11 the place.
    encoders.BACKBONES["toy"] = encoders.Backbone(None, 32, 2, 16)
    out = root / "features" / "toy"
    out.mkdir(parents=True)
    for split in ("train", "val", "test"):
        for s, rows in enumerate(shard_rows(data, split)):
            features = []
            for r in rows:
                i = int(data.coco_ids[r]) - 1000
                x = rng.normal(0, 0.05, (4, 16)).astype(np.float16)
                x[:, 12:] += 1  # a shared background, as real feature maps have no empty regions
                x[1, i % 8] += 2
                x[2, 8 + (i // 8) % 4] += 2
                features.append(x)
            write_features(out, split, s, rows, features)
    return data, root


@pytest.fixture()
def photos(tmp_path):
    """COCO-style folders with both naming schemes and different aspect ratios."""
    for folder, name, shape in (("train2017", "{:012d}.jpg", (60, 90)), ("val2014", "COCO_val2014_{:012d}.jpg", (120, 50))):
        (tmp_path / "coco" / folder).mkdir(parents=True)
        for i in range(3):
            img = np.full((*shape, 3), 40 * i + 30, np.uint8)
            cv2.imwrite(str(tmp_path / "coco" / folder / name.format(i + (100 if folder == "val2014" else 0))), img)
    return tmp_path / "coco"
