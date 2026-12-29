"""Pretrained CNN backbones and extraction of their spatial feature grids."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import keras

from .config import GRIDS
from .dataset import CaptionData
from .images import shard_path, shard_rows


@dataclass(frozen=True)
class Backbone:
    build: Callable[..., keras.Model]
    input_size: int
    grid: int
    dim: int
    preprocess: Callable | None = None  # None: the network normalises its own input

    @property
    def regions(self) -> int:
        return self.grid**2


_apps = keras.applications
BACKBONES: dict[str, Backbone] = {
    "resnet50": Backbone(_apps.ResNet50, *GRIDS["resnet50"], _apps.resnet50.preprocess_input),
    "inceptionv3": Backbone(_apps.InceptionV3, *GRIDS["inceptionv3"], _apps.inception_v3.preprocess_input),
    "efficientnetv2l": Backbone(_apps.EfficientNetV2L, *GRIDS["efficientnetv2l"]),
    "convnext_base": Backbone(_apps.ConvNeXtBase, *GRIDS["convnext_base"]),
    "convnext_large": Backbone(_apps.ConvNeXtLarge, *GRIDS["convnext_large"]),
}


@contextmanager
def _one_at_a_time():
    """Two GPU workers must not download the same weights file at the same moment."""
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return
    folder = Path(os.environ.get("KERAS_HOME", Path.home() / ".keras"))
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "captioning.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def build_encoder(name: str, weights: str | None = "imagenet", policy: str = "float32",
                  image_dtype: str = "uint8", output_dtype: str = "float16") -> keras.Model:
    """Images with values 0-255 (batch, size, size, 3) -> features (batch, regions, dim)."""
    spec = BACKBONES[name]
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy(policy)
    try:
        with _one_at_a_time():
            cnn = spec.build(include_top=False, weights=weights, input_shape=(spec.input_size, spec.input_size, 3))
        images = keras.Input((spec.input_size, spec.input_size, 3), dtype=image_dtype)
        x = keras.ops.cast(images, "float32")
        if spec.preprocess is not None:
            x = spec.preprocess(x)
        x = cnn(x, training=False)
        x = keras.ops.reshape(x, (-1, spec.regions, spec.dim))
        # Stay inside float16's range, which one stray activation could otherwise leave.
        x = keras.ops.clip(keras.ops.cast(x, "float32"), -6e4, 6e4)
        encoder = keras.Model(images, keras.ops.cast(x, output_dtype), name=f"{name}_grid")
    finally:
        keras.config.set_dtype_policy(previous)
    encoder.trainable = False
    return encoder


def feature_dir(root: Path, encoder: str) -> Path:
    return Path(root) / encoder


def missing_shards(data: CaptionData, image_dir: Path, out_root: Path, name: str, suffix: str,
                   train_images: int | None) -> list[tuple[Path, Path, int]]:
    """(photo file, feature file, images) for every feature shard that does not exist yet."""
    out_dir = feature_dir(out_root, name)
    shards = [(shard_path(image_dir, split, i), shard_path(out_dir, split, i, suffix), len(rows))
              for split, limit in (("val", None), ("test", None), ("train", train_images))
              for i, rows in enumerate(shard_rows(data, split, limit))]
    return [s for s in shards if not s[1].exists()]


def extract_features(data: CaptionData, image_dir: Path, out_root: Path, name: str, engine,
                     train_images: int | None, weights: str | None = "imagenet",
                     log: Callable[[str], None] = print, part: tuple[int, int] = (0, 1)) -> Path:
    """Write one feature shard per image shard. Finished shards are skipped.

    `part` = (i, n) does every n-th shard, so that n GPUs can share the work.
    """
    spec = BACKBONES[name]
    out_dir = feature_dir(out_root, name)
    out_dir.mkdir(parents=True, exist_ok=True)
    every = missing_shards(data, image_dir, out_root, name, engine.suffix, train_images)
    todo = every[part[0]::part[1]]
    missing = [str(src) for src, _, _ in todo if not src.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image shards are missing, e.g. {missing[0]}. Run 'images' first.")
    (out_dir / "meta.json").write_text(json.dumps(
        {"encoder": name, "regions": spec.regions, "dim": spec.dim, "weights": weights}))
    if todo:
        engine.extract(name, weights, todo, log)
    else:
        log(f"{name}: all feature shards already done")
    return out_dir
