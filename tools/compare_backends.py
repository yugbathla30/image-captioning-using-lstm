"""Shows that two backends, or two devices, compute the same thing.

    KERAS_BACKEND=tensorflow python tools/compare_backends.py write folder
    KERAS_BACKEND=torch      python tools/compare_backends.py check folder

    KERAS_BACKEND=torch KERAS_TORCH_DEVICE=cpu python tools/compare_backends.py write folder
    KERAS_BACKEND=torch                        python tools/compare_backends.py check folder   # GPU

Both start from the same weights and batches. Compared are: captions and attention, the loss, the
weights after six optimiser steps (clipping, schedule and weight decay included), one SCST update,
beam search, and the backbones' features (with random weights, unless --imagenet).
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from itertools import islice
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import keras
import numpy as np
from keras import ops

from captioning import backend
from captioning.checkpoint import to_numpy
from captioning.config import Config
from captioning.decoder import build_decoder
from captioning.encoders import BACKBONES, build_encoder
from captioning.records import parse_example, read_records
from captioning.search import SearchSettings, beam_search, roll_out
from captioning.text import Vocabulary
from captioning.train import _make_optimizer

VOCAB = Vocabulary([f"word{i}" for i in range(296)])
REGIONS, DIM, IMAGES, STEPS = 49, 64, 8, 6
BASE = dict(name="x", units=48, embed_dim=32, attention_dim=40, feature_dim=56, dropout=0.0, batch_images=IMAGES)
CASES = {
    "single": Config(**BASE),
    "two_layer": Config(**BASE, decoder="two_layer", schedule="warmup_cosine", epochs=2, learning_rate=2e-3,
                        weight_decay=0.05, clip_norm=0.05, label_smoothing=0.1),
    "gru_luong": Config(**BASE, cell="gru", attention="luong"),
    "rnn_none": Config(**BASE, cell="rnn", attention="none", attention_reg=0.0),
}


def training_steps(engine, cfg, model, optimizer):
    """The engine's training steps without a dataset. For TensorFlow these are the ones for several devices: they need no data to
    be built, and a test compares them with the ones for a single GPU."""
    if backend.NAME == "torch":
        return engine.steps(cfg, model, optimizer, None, None)
    from captioning.tf_engine import TFSteps

    return TFSteps(engine, cfg, model, optimizer, None, None)


def one_step(engine, cfg, model, optimizer, features, captions):
    """One supervised update through the engine's real training step. Returns the loss."""
    steps = training_steps(engine, cfg, model, optimizer)
    if backend.NAME == "torch":
        return [float(steps.supervised_step(engine.tensor(f), engine.tensor(c), 0, 0.0)) for f, c in zip(features, captions)]
    import tensorflow as tf

    rows = np.zeros((len(features), IMAGES), np.int32)
    it = iter(tf.data.Dataset.from_tensor_slices((features, captions, rows)))
    return [float(steps._supervised_loop(it, tf.constant(1), tf.constant(0.0))) for _ in features]


def one_scst_step(engine, cfg, model, optimizer, features, sampled, advantage):
    import dataclasses

    steps = training_steps(engine, dataclasses.replace(cfg, scst_samples=2, clip_norm=1.0), model, optimizer)
    if backend.NAME == "torch":
        import captioning.torch_engine as t

        t.train_batches = lambda *a: iter([(features, None, np.arange(IMAGES))])
        t.roll_out = lambda model, f, k, seed: (engine.tensor(sampled), None)
        steps.engine.part_images = IMAGES
        steps.reinforce_epoch(0, lambda rows, words: (advantage, 0.0), lambda n: None)
        return
    import tensorflow as tf

    steps._reinforce(tf.constant(features), tf.constant(sampled), tf.constant(advantage))


def measure(folder: Path, args) -> dict[str, np.ndarray]:
    engine, out, rng = backend.detect_engine(), {}, np.random.default_rng(0)
    features = rng.normal(size=(STEPS, IMAGES, REGIONS, DIM)).astype(np.float16)
    captions = rng.integers(4, len(VOCAB), (STEPS, IMAGES, 5, 22)).astype(np.int32)
    for i in np.ndindex(STEPS, IMAGES, 5):  # captions of different lengths
        n = rng.integers(4, 22)
        captions[i][0], captions[i][n:] = 1, 0
        captions[i][n - 1] = 2
    for name, cfg in CASES.items():
        model = build_decoder(cfg, len(VOCAB), REGIONS, DIM)
        r = np.random.default_rng(1)
        for v in model.variables:
            v.assign(r.normal(0, 0.12, v.shape).astype(np.float32))
        x, words = ops.convert_to_tensor(features[0]), ops.convert_to_tensor(captions[0][:, 0, :-1])
        logits, alphas = model(x, words)
        out[f"{name}/logits"], out[f"{name}/attention"] = ops.convert_to_numpy(logits), ops.convert_to_numpy(alphas)
        optimizer = _make_optimizer(cfg, model, STEPS)
        out[f"{name}/losses"] = np.array(one_step(engine, cfg, model, optimizer, features, captions))
        for v, a in zip(model.trainable_variables, to_numpy(model.trainable_variables)):
            out[f"{name}/after/{v.path}"] = a
        for label, s in {"greedy": SearchSettings(beam=1), "beam5": SearchSettings(beam=5),
                         "rules": SearchSettings(beam=4, length_penalty=0.7, block_trigrams=True, complete_endings=True)}.items():
            found = roll_out(model, x) if s.beam == 1 else beam_search(model, x, s, VOCAB)
            out[f"{name}/{label}_words"], out[f"{name}/{label}_attention"] = map(ops.convert_to_numpy, found)
        sampled = captions[1][:, :2, 1:].reshape(IMAGES * 2, 21)
        one_scst_step(engine, cfg, model, optimizer, features[1], sampled, r.normal(size=IMAGES * 2).astype(np.float32))
        for v, a in zip(model.trainable_variables, to_numpy(model.trainable_variables)):
            out[f"{name}/after_scst/{v.path}"] = a
    photos = _photos(rng)
    for name in args.encoders:
        spec = BACKBONES[name]
        images = np.stack([decode(p, spec.input_size) for p in photos])
        path = folder / f"{name}.weights.h5"
        for policy in ("float32", engine.encoder_policy):
            keras.utils.set_random_seed(0)
            encoder = build_encoder(name, "imagenet" if args.imagenet else None, policy, output_dtype="float32")
            if not args.imagenet:
                encoder.load_weights(path) if path.exists() else encoder.save_weights(path)
            key = f"encoder/{name}" if policy == "float32" else f"half precision/{name}"
            if key not in out:
                out[key] = np.concatenate([ops.convert_to_numpy(encoder(i[None], training=False)) for i in images])
            del encoder
            keras.backend.clear_session()
            gc.collect()
    return out


def _photos(rng) -> list[np.ndarray]:
    """Four real photos when the prepared data is there, otherwise coloured blocks."""
    shard = Path(os.environ.get("CAPTIONING_DATA", "data")) / "images" / "val-00000.tfrecord"
    if shard.exists():
        records = [parse_example(r) for r in islice(read_records(shard), 4)]
        return [cv2.imdecode(np.frombuffer(r["jpeg"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for r in records]
    return [np.kron(rng.integers(0, 256, (12, 12, 3)), np.ones((32, 32, 1))).astype(np.uint8) for _ in range(4)]


def decode(photo: np.ndarray, size: int) -> np.ndarray:
    return photo if size == photo.shape[0] else cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["write", "check"])
    p.add_argument("folder", type=Path)
    p.add_argument("--imagenet", action="store_true", help="use the pretrained backbones")
    p.add_argument("--encoders", nargs="*", default=list(BACKBONES))
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    mine = measure(args.folder, args)
    if args.action == "write":
        np.savez(args.folder / "reference.npz", **mine)
        return
    reference, good, worst = np.load(args.folder / "reference.npz"), True, {}
    for key, b in mine.items():
        if key.startswith("half precision/"):
            # Rounding differs by design, so the test is whether the features carry the same content.
            a = reference[key.replace("half precision", "encoder")]
            match = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            print(f"{key:<32} correlation with full precision {match:.5f}  {'fine' if match > 0.999 else 'POOR'}")
            continue
        a = reference[key]
        assert a.shape == b.shape, f"{key}: {a.shape} and {b.shape}"
        if key.endswith("_words"):
            # Two words can be almost equally likely, so rounding may change one caption.
            changed = int((a != b).any(1).sum())
            print(f"{key:<32} {len(a) - changed} of {len(a)} captions identical")
            good &= changed <= 1
            same = (a == b).all(1)
            continue
        if key.endswith("_attention"):
            a, b = a[same], b[same]
        group = "/".join(key.split("/")[:2])
        worst[group] = max(worst.get(group, 0.0), float(np.abs(a.astype(np.float64) - b).max() / max(1e-3, np.abs(a).max())))
    for group, error in worst.items():
        print(f"{group:<32} largest relative difference {error:.1e}")
    print("SAME" if good and max(worst.values()) < 5e-3 else "DIFFERENT")


if __name__ == "__main__":
    main()
