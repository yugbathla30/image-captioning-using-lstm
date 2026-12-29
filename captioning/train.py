"""Training: cross-entropy (optionally with scheduled sampling) and SCST fine-tuning.

One loop serves both. After every epoch it decodes the validation split, scores it with CIDEr-D,
saves a resumable state, and keeps the weights with the best score.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import keras
import numpy as np
import yaml

from . import checkpoint
from .cider import CiderD
from .config import Config
from .dataset import CaptionData
from .decoder import CaptionDecoder, build_decoder
from .encoders import BACKBONES
from .search import GREEDY, SearchSettings
from .text import PAD, tokenize

Log = Callable[[str], None]
PROGRESS_SECONDS = 120  # time between progress messages within an epoch


# Reward ------------------------------------------------------------------------------------------

class Reward:
    """CIDEr-D of sampled captions, minus the mean of the other samples of the same image.

    The end token counts as a word in both captions and references. Without it, SCST learns to stop
    early and produces endings such as "a man riding a".
    """

    def __init__(self, data: CaptionData, train_images: int | None, samples: int):
        rows = data.rows("train", train_images)
        references = {r: [self._cut(c[1:]) for c in data.table[r, : data.counts[r]]] for r in rows}
        self._scorer = CiderD(references, cache=False)
        self._samples = samples

    @staticmethod
    def _cut(ids: np.ndarray) -> tuple[int, ...]:
        return tuple(int(i) for i in ids if i != PAD)

    def __call__(self, rows: np.ndarray, sampled: np.ndarray) -> tuple[np.ndarray, float]:
        k = self._samples
        scores = np.array([self._scorer.score_many(int(r), [self._cut(s) for s in sampled[i * k:(i + 1) * k]])
                           for i, r in enumerate(rows)], np.float32)
        others = (scores.sum(1, keepdims=True) - scores) / (k - 1)
        return (scores - others).reshape(-1), float(scores.mean())


# Decoding a split --------------------------------------------------------------------------------

class SplitDecoder:
    """Captions a whole split."""

    def __init__(self, model: CaptionDecoder, data: CaptionData, feature_root: Path, cfg: Config, engine):
        self.data = data
        self._run = engine.decoder(model, data, feature_root, cfg.encoder)

    def __call__(self, split: str, settings: SearchSettings = GREEDY, limit: int | None = None,
                 with_attention: bool = False) -> dict[int, dict]:
        """{coco_id: {"words": [...], "alpha": (words, regions) or absent}}"""
        captions = {}
        for words, alphas, rows in self._run(split, settings, limit, with_attention):
            for i in np.flatnonzero(rows >= 0):
                text = self.data.vocab.decode(words[i])
                entry = {"words": text}
                if with_attention:
                    entry["alpha"] = alphas[i, : len(text)].astype(np.float32)
                captions[int(self.data.coco_ids[rows[i]])] = entry
        return captions


def quick_scorer(data: CaptionData, split: str) -> CiderD:
    """CIDEr-D over a split's references with the built-in tokenizer (no Java needed)."""
    return CiderD({i: [tokenize(c) for c in caps] for i, caps in data.references(split).items()})


# The loop ----------------------------------------------------------------------------------------

def _make_optimizer(cfg: Config, model: CaptionDecoder, steps: int) -> keras.optimizers.Optimizer:
    rate: float | keras.optimizers.schedules.LearningRateSchedule = cfg.learning_rate
    if cfg.schedule == "warmup_cosine":
        warmup = max(1, round(cfg.warmup_epochs * steps))
        rate = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0, warmup_target=cfg.learning_rate, warmup_steps=warmup,
            decay_steps=max(1, cfg.epochs * steps - warmup), alpha=0.01)
    elif cfg.schedule != "constant":
        raise ValueError(f"Unknown schedule '{cfg.schedule}'")
    optimizer = keras.optimizers.AdamW(rate, weight_decay=cfg.weight_decay)
    # Decay only weight matrices, not biases, normalisation or word vectors.
    optimizer.exclude_from_weight_decay(var_list=[v for v in model.trainable_variables
                                                  if len(v.shape) < 2 or "embed" in v.path])
    optimizer.build(model.trainable_variables)
    return optimizer


class Trainer:
    """Trains one experiment and keeps its files in `runs_dir/<run name>`.

    `save_minutes` spaces out writes to slow or quota-limited storage such as Google Drive. A
    session that dies loses at most that much training.
    """

    def __init__(self, cfg: Config, data: CaptionData, feature_root: Path, runs_dir: Path, engine,
                 log: Log = print, save_minutes: float = 0.0):
        if cfg.batch_images % engine.replicas:
            raise ValueError(f"batch_images={cfg.batch_images} does not divide over {engine.replicas} devices")
        self.cfg, self.data, self.root, self.engine, self.log = cfg, data, Path(feature_root), engine, log
        self.runs_dir = Path(runs_dir)
        self.dir = self.runs_dir / cfg.run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps = len(data.rows("train", cfg.train_images)) // cfg.batch_images
        spec = BACKBONES[cfg.encoder]
        with engine.scope():
            self.model = build_decoder(cfg, len(data.vocab), spec.regions, spec.dim, engine.decoder_policy)
            self.optimizer = _make_optimizer(cfg, self.model, self.steps)
        self.decode = SplitDecoder(self.model, data, self.root, cfg, engine)
        self.scorer = quick_scorer(data, "val")
        self.history: list[dict] = []
        self.epoch = 0
        self.averages: list[np.ndarray] | None = None
        self.save_minutes = save_minutes
        self._last_save = time.time()
        self._best: tuple[list[np.ndarray], dict] | None = None  # best weights not yet on disk
        self._engine_steps = engine.steps(cfg, self.model, self.optimizer, data, self.root)

    # Epochs

    def _run_epoch(self) -> dict:
        began = shown = time.time()
        done, waited = 0, getattr(self._engine_steps, "waited", None)

        def after(n: int) -> None:
            nonlocal done, shown
            done += n
            self._average_weights(n)
            if time.time() - shown > PROGRESS_SECONDS and done < self.steps:
                shown = time.time()
                left = (shown - began) / done * (self.steps - done) / 60
                self.log(f"{self.cfg.run_name}  epoch {self.epoch + 1:>2}  step {done}/{self.steps}  {left:.0f} min left"
                         + (f"  waiting for data {100 * (self._engine_steps.waited - waited) / (shown - began):.0f}%" if waited is not None else ""))

        if self.cfg.scst:
            return {"reward": self._engine_steps.reinforce_epoch(self.epoch, self.reward, after)}
        ramp = min(1.0, self.epoch / max(1, self.cfg.scheduled_sampling_epochs))
        return {"loss": self._engine_steps.supervised_epoch(
            self.epoch, self.steps, self.cfg.scheduled_sampling * ramp, after)}

    def _average_weights(self, steps: int) -> None:
        """Exponential moving average of the weights, kept on the host.

        Updating once per chunk with momentum**steps tracks a per-step average closely. It works the
        same on any hardware and is saved with the checkpoint.
        """
        if not self.cfg.ema:
            return
        current = checkpoint.to_numpy(self.model.trainable_variables)
        if self.averages is None:
            self.averages = current
            return
        keep = self.cfg.ema**steps
        self.averages = [keep * a + (1 - keep) * c for a, c in zip(self.averages, current)]

    # Validation and state

    def validate(self) -> float:
        captions = self.decode("val", GREEDY)
        return self.scorer.mean((i, c["words"]) for i, c in captions.items())

    def _validate_and_keep_best(self) -> float:
        raw = None
        if self.averages is not None:
            # Score and save the averaged weights, then go back to training the raw ones.
            raw = checkpoint.to_numpy(self.model.trainable_variables)
            for v, a in zip(self.model.trainable_variables, self.averages):
                v.assign(a)
        score = self.validate()
        if score > self.best:
            self._best = checkpoint.to_numpy(self.model.variables), {
                "epoch": self.epoch + 1, "val_cider_greedy": score, "config": self.cfg.to_dict(),
                "vocab_size": len(self.data.vocab), "split_hash": self.data.summary["split_hash"]}
        if raw is not None:
            for v, a in zip(self.model.trainable_variables, raw):
                v.assign(a)
        return score

    def _save(self) -> None:
        """Write state, best weights and history together, so they always describe the same epoch."""
        if self._best is not None:
            checkpoint.save_weights(self.dir / "best.npz", *self._best)
            self._best = None
        checkpoint.save_state(self.dir / "last.npz", self.model, self.optimizer,
                              {"epoch": self.epoch, "history": self.history,
                               "split_hash": self.data.summary["split_hash"]}, self.averages)
        (self.dir / "history.json").write_text(json.dumps(self.history, indent=1))
        self._last_save = time.time()

    @property
    def best(self) -> float:
        return max((h["val_cider"] for h in self.history), default=float("-inf"))

    def _since_best(self) -> int:
        scores = [h["val_cider"] for h in self.history]
        return len(scores) - 1 - int(np.argmax(scores)) if scores else 0

    def _start(self) -> None:
        state = self.dir / "last.npz"
        saved = self.cfg.to_dict()
        checkpoint.recover(self.dir / "best.npz")
        if checkpoint.recover(state):
            before = yaml.safe_load((self.dir / "config.yaml").read_text())
            changed = {k for k in saved if before.get(k) != saved[k]} - {"description", "stage", "compare_to", "patience"}
            if self.cfg.schedule == "constant":
                changed.discard("epochs")  # training longer is safe; a cosine schedule would change shape
            if changed:
                raise ValueError(f"Run '{self.cfg.run_name}' already exists with other settings for {sorted(changed)}. "
                                 "Give the new experiment its own config name.")
            meta, self.averages = checkpoint.load_state(state, self.model, self.optimizer)
            if meta["split_hash"] != self.data.summary["split_hash"]:
                raise ValueError("This run was trained on a different split.")
            self.epoch, self.history = meta["epoch"], meta["history"]
            self.log(f"{self.cfg.run_name}: resuming after epoch {self.epoch}, best CIDEr {self.best:.4f}")
        elif self.cfg.init_from:
            source = self.runs_dir / self.cfg.init_from / "best.npz"
            checkpoint.load_weights(source, self.model)
            # The starting weights compete for "best", so fine-tuning can never end up worse.
            self.epoch = -1
            score = self._validate_and_keep_best()
            self.epoch = 0
            self.history.append({"epoch": 0, "val_cider": score})
            self.log(f"{self.cfg.run_name}: starting from {self.cfg.init_from}, val CIDEr {score:.4f}")
        (self.dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))

    def fit(self, max_minutes: float | None = None) -> str:
        """Train until done, early stop, or the time budget. Returns "finished" or "paused".

        Every call completes at least one epoch, so repeated calls always make progress.
        """
        self._start()
        began = time.time()
        if self.cfg.scst:
            self.reward = Reward(self.data, self.cfg.train_images, self.cfg.scst_samples)
        seconds = 0.0
        while self.epoch < self.cfg.epochs and self._since_best() < self.cfg.patience:
            if max_minutes and seconds and time.time() - began + 1.2 * seconds > 60 * max_minutes:
                self._save()
                self.log(f"{self.cfg.run_name}: paused after epoch {self.epoch}; run again to continue")
                return "paused"
            t, waited = time.time(), getattr(self._engine_steps, "waited", None)
            stats = self._run_epoch()
            train_seconds = time.time() - t
            score = self._validate_and_keep_best()
            seconds = time.time() - t
            marker = " *" if score > self.best else ""
            self.history.append({"epoch": self.epoch + 1, **stats, "val_cider": score,
                                 "train_seconds": round(train_seconds, 1), "seconds": round(seconds, 1),
                                 "hardware": self.engine.hardware})
            self.epoch += 1
            if time.time() - self._last_save >= 60 * self.save_minutes:
                self._save()
            shown = "  ".join(f"{k} {v:.4f}" for k, v in stats.items())
            self.log(f"{self.cfg.run_name}  epoch {self.epoch:>2}  {shown}  val CIDEr {score:.4f}{marker}  {seconds:.0f}s"
                     + (f"  waiting for data {100 * (self._engine_steps.waited - waited) / train_seconds:.0f}%" if waited is not None else ""))
        self._save()
        (self.dir / "finished.json").write_text(json.dumps({"epochs": self.cfg.epochs, "best_val_cider": self.best}))
        self.log(f"{self.cfg.run_name}: finished, best greedy val CIDEr {self.best:.4f}")
        return "finished"


def load_run(run_dir: Path, data: CaptionData, engine) -> tuple[Config, CaptionDecoder, dict]:
    """Rebuild a trained decoder from its run directory."""
    from .config import config_from_dict

    run_dir = Path(run_dir)
    cfg = config_from_dict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    spec = BACKBONES[cfg.encoder]
    with engine.scope():
        model = build_decoder(cfg, len(data.vocab), spec.regions, spec.dim, engine.search_policy)
    checkpoint.recover(run_dir / "best.npz")
    meta = checkpoint.load_weights(run_dir / "best.npz", model)
    if meta["split_hash"] != data.summary["split_hash"]:
        raise ValueError(f"{run_dir.name} was trained on a different split.")
    return cfg, model, meta
