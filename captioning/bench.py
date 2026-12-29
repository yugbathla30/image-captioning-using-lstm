"""How fast is this machine? Times real training steps on random features, so nothing has to be prepared.

The result is an estimate for planning a session. It says nothing about caption quality.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Callable

import keras
import numpy as np

from . import backend
from .config import Config
from .dataset import CaptionData
from .decoder import build_decoder
from .encoders import BACKBONES
from .images import SHARD_ROWS, shard_path
from .train import Reward, _make_optimizer


def _peak_memory_gb() -> float:
    if backend.NAME == "tensorflow":
        import tensorflow as tf

        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e9 if tf.config.list_physical_devices("GPU") else 0.0
    import torch

    return torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0


def _use_fake_batches(cfg: Config, data: CaptionData, engine) -> Callable[[int], None]:
    """Replace the engine's training data by one batch of random features. Returns a function that sets the epoch's length."""
    spec, rng = BACKBONES[cfg.encoder], np.random.default_rng(0)
    count = len(data.rows("train", cfg.train_images))
    rows = rng.choice(count, cfg.batch_images, replace=count < cfg.batch_images)
    captions = data.table[rows, : cfg.captions_per_image]
    features = rng.normal(0, 1, (cfg.batch_images, spec.regions, spec.dim)).astype(np.float16)
    length = [1]
    if backend.NAME == "tensorflow":
        import tensorflow as tf

        from . import tf_engine

        batch = tf.data.Dataset.from_tensors((tf.cast(features, engine.feature_dtype), captions, rows.astype(np.int32)))
        tf_engine.train_dataset = lambda *a: (batch.repeat(length[0]), length[0])
    else:
        from . import torch_engine

        torch_engine.train_batches = lambda *a: iter([(features, captions, rows)] * length[0])
    return lambda n: length.__setitem__(0, n)


def time_experiment(cfg: Config, data: CaptionData, engine, steps: int = 30) -> dict:
    """Seconds per training step and minutes per epoch."""
    spec = BACKBONES[cfg.encoder]
    per_epoch = len(data.rows("train", cfg.train_images)) // cfg.batch_images
    with engine.scope():
        model = build_decoder(cfg, len(data.vocab), spec.regions, spec.dim, engine.decoder_policy)
        optimizer = _make_optimizer(cfg, model, per_epoch)
    set_length = _use_fake_batches(cfg, data, engine)
    trainer = engine.steps(cfg, model, optimizer, data, None)
    if cfg.scst:
        reward = Reward(data, 1000, cfg.scst_samples)
        reward_of = lambda rows, sampled: reward(rows % 1000, sampled)  # noqa: E731
        run = lambda n: trainer.reinforce_epoch(0, reward_of, lambda _: None)  # noqa: E731
    else:
        run = lambda n: trainer.supervised_epoch(0, n, 0.1, lambda _: None)  # noqa: E731
    seconds = []
    for n in (2, steps):  # the first two steps include compiling
        set_length(n)
        began = time.time()
        run(n)
        seconds.append(time.time() - began)
    step = seconds[1] / steps
    result = {"backend": backend.NAME, "hardware": engine.hardware, "first_steps_seconds": round(seconds[0], 1),
              "step_seconds": round(step, 4), "epoch_minutes": round(per_epoch * step / 60, 2), "epochs": cfg.epochs,
              "most_hours": round(cfg.epochs * per_epoch * step / 3600, 2), "peak_memory_gb": round(_peak_memory_gb(), 1)}
    keras.backend.clear_session()
    return result


def time_encoder(name: str, images: Path, engine, weights: str | None, log) -> dict:
    """Photos per second, from reading the files to writing the features. The first shard includes compiling."""
    with tempfile.TemporaryDirectory() as folder:
        todo = [(shard_path(images, "val", i), shard_path(Path(folder), "val", i, engine.suffix), SHARD_ROWS) for i in range(3)]
        stamps = [time.time()]

        def note(text: str) -> None:
            stamps.append(time.time())
            log(text)

        for t in todo[:1], todo[1:]:
            engine.extract(name, weights, t, lambda s: None)
            note(f"{name}: {len(t)} shard(s) in {time.time() - stamps[-1]:.0f}s")
    return {"hardware": engine.hardware, "images_per_second": round(2 * SHARD_ROWS / (stamps[2] - stamps[1]), 1),
            "first_shard_seconds": round(stamps[1] - stamps[0], 1)}


def write(out: Path, name: str, result: dict) -> None:
    """Add one result to a small JSON file. Every process writes to a file of its own."""
    found = json.loads(out.read_text()) if out.exists() else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**found, name: result}, indent=1))
