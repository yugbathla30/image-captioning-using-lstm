"""PyTorch engine: an Apple GPU through Metal, one NVIDIA GPU, or CPU.

Used on your own computers: TensorFlow's Metal plugin has open reports of wrong results on M4 chips, and
TensorFlow has no GPU support on Windows. The Keras models are the same ones.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator

import cv2
import keras
import numpy as np
import torch

from .backend import fold
from .config import Config
from .dataset import SEQ_LEN, CaptionData
from .encoders import BACKBONES, build_encoder, feature_dir
from .images import SHARD_ROWS, STORED_SIZE, shard_path, shard_rows
from .losses import caption_loss, policy_loss
from .records import parse_example, read_records
from .search import SearchSettings, generate, mask_sequence_logits, roll_out
from .text import BOS, PAD

CHUNK = 50  # steps between two looks at the loss: reading it makes the CPU wait for the GPU


class TorchEngine:
    suffix = ".npy"  # file type of the feature shards
    replicas = 1
    decoder_policy = search_policy = "float32"

    def __init__(self, part_images: int = 32):
        self.device = keras.ops.zeros(()).device
        self.kind = self.device.type  # "mps", "cuda" or "cpu"
        # Batches are processed in parts of this many images to limit memory. Gradients are summed,
        # so the result is that of the whole batch.
        self.part_images = part_images

    @property
    def hardware(self) -> str:
        return {"mps": "Apple GPU", "cuda": "NVIDIA GPU"}.get(self.kind, "CPU")

    @property
    def encoder_policy(self) -> str:
        chosen = os.environ.get("CAPTIONING_ENCODER_POLICY")
        return chosen or ("float32" if self.kind == "cpu" else "mixed_float16")

    def scope(self):
        return keras.device(str(self.device))

    def steps(self, cfg: Config, model, optimizer, data: CaptionData, root: Path) -> "TorchSteps":
        return TorchSteps(self, cfg, model, optimizer, data, root)

    def tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    def free(self) -> None:
        gc.collect()
        if self.kind == "mps":
            torch.mps.empty_cache()
        elif self.kind == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def decoder(self, model, data: CaptionData, root: Path, encoder: str, batch: int = 50) -> Callable[..., Iterator]:
        """A function (split, settings, limit) that yields (words, attention, rows) as NumPy batches."""

        def run(split: str, settings: SearchSettings, limit: int | None = None, with_attention: bool = False):
            store = FeatureStore(data, root, encoder, split, limit)
            rows = np.arange(store.first, store.first + store.count)
            for part, features in _prefetch(np.array_split(rows, -(-len(rows) // batch)), store.read):
                with torch.no_grad():
                    words, alphas = generate(model, self.tensor(features), settings, data.vocab)
                yield words.cpu().numpy(), alphas.float().cpu().numpy() if with_attention else None, part
            store.close()

        return run

    def extract(self, name: str, weights: str | None, todo: list[tuple[Path, Path, int]], log) -> None:
        """Write one feature shard per image shard."""
        spec = BACKBONES[name]
        encoder = build_encoder(name, weights, self.encoder_policy)
        start, done, total = time.time(), 0, sum(n for _, _, n in todo)
        for source, target, count in todo:
            partial = target.with_suffix(".partial")
            shard = np.lib.format.open_memmap(partial, "w+", np.float16, (count, spec.regions, spec.dim))
            filled = 0
            for images in _image_batches(source, spec.input_size):
                with torch.no_grad():
                    features = encoder(self.tensor(images), training=False)
                shard[filled:filled + len(images)] = features.cpu().numpy()
                filled += len(images)
            if filled != count:
                raise ValueError(f"{source} holds {filled} images instead of {count}")
            shard.flush()
            del shard
            partial.rename(target)
            done += count
            speed = done / (time.time() - start)
            log(f"{name}: {done}/{total} images  {speed:.1f} images/s  {(total - done) / speed / 60:.0f} min left")
        del encoder
        keras.backend.clear_session()
        self.free()


# Data --------------------------------------------------------------------------------------------

def _prefetch(items, function, workers: int = 3, ahead: int = 4):
    """Yield (item, function(item)) in order, computed by background threads."""
    with ThreadPoolExecutor(workers) as pool:
        waiting: deque = deque()
        for item in items:
            waiting.append((item, pool.submit(function, item)))
            if len(waiting) > ahead:
                item, future = waiting.popleft()
                yield item, future.result()
        while waiting:
            item, future = waiting.popleft()
            yield item, future.result()


def _ahead(generator: Iterator, size: int = 4) -> Iterator:
    """Run a generator in one background thread, `size` items ahead."""
    with ThreadPoolExecutor(1) as pool:
        waiting = deque(pool.submit(next, generator, None) for _ in range(size))
        while (item := waiting.popleft().result()) is not None:
            waiting.append(pool.submit(next, generator, None))
            yield item


def decode_image(jpeg: bytes, size: int) -> np.ndarray:
    """RGB uint8 (size, size, 3), resized like the TensorFlow engine does it."""
    image = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if size == STORED_SIZE:
        return image
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
    x = torch.nn.functional.interpolate(x, (size, size), mode="bilinear", antialias=True)
    return x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()


def _image_batches(path: Path, size: int, batch: int = 20) -> Iterator[np.ndarray]:
    records = [parse_example(r) for r in read_records(path)]
    rows = [r["row"] for r in records]
    if rows != list(range(rows[0], rows[0] + len(rows))):
        raise ValueError(f"{path} is not in row order")
    parts = [records[i:i + batch] for i in range(0, len(records), batch)]
    for _, images in _prefetch(parts, lambda part: np.stack([decode_image(r["jpeg"], size) for r in part]), workers=4):
        yield images


class FeatureStore:
    """Reads cached features of a split.

    Plain reads instead of memory mapping: the features are larger than the memory, and mapped
    files are then read in thousands of tiny pieces, which is very slow on Windows and hard disks.
    """

    def __init__(self, data: CaptionData, root: Path, encoder: str, split: str, limit: int | None):
        self._paths = [shard_path(feature_dir(root, encoder), split, i, TorchEngine.suffix)
                       for i in range(len(shard_rows(data, split, limit)))]
        missing = [p for p in self._paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} feature shards are missing, e.g. {missing[0]}. Run 'train' first.")
        rows = data.rows(split, limit)
        self.first, self.count = rows.start, len(rows)
        shards = [np.load(p, mmap_mode="r") for p in self._paths]  # only to learn where the numbers start
        self._offsets, self._shape = [int(s.offset) for s in shards], shards[0].shape[1:]
        self._files: dict[int, object] = {}  # kept open: virus scanners check a file whenever it is opened
        self._lock = threading.Lock()

    def read(self, rows: np.ndarray) -> np.ndarray:
        """Features of any rows. Neighbouring rows are read in one go."""
        rows = np.asarray(rows) - self.first
        out = np.empty((len(rows), *self._shape), np.float16)
        size = out[:1].nbytes
        breaks = np.flatnonzero((np.diff(rows) != 1) | (rows[1:] % SHARD_ROWS == 0)) + 1
        for a, b in zip([0, *breaks], [*breaks, len(rows)]):
            shard, position = divmod(int(rows[a]), SHARD_ROWS)
            with self._lock:
                if shard not in self._files:
                    self._files[shard] = open(self._paths[shard], "rb")
                self._files[shard].seek(self._offsets[shard] + position * size)
                got = self._files[shard].readinto(out[a:b])
            if got != (b - a) * size:
                raise OSError(f"{self._paths[shard]} is incomplete. Delete it and run this again.")
        return out

    def close(self) -> None:
        for f in self._files.values():
            f.close()


BLOCK, WINDOW = 32, 1024  # images read in one go, and images shuffled together in memory


def _shuffled_windows(count: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """An epoch's order as (rows to load, order within them).

    Loading images one by one in random order is slow, so whole blocks are drawn at random, 32 of
    them are loaded together, and their images are shuffled. The images are stored in random order
    in the first place, so a block is already a random sample.
    """
    blocks = rng.permutation(-(-count // BLOCK))
    windows = []
    for i in range(0, len(blocks), WINDOW // BLOCK):
        rows = (np.sort(blocks[i:i + WINDOW // BLOCK])[:, None] * BLOCK + np.arange(BLOCK)).ravel()
        rows = rows[rows < count]
        windows.append((rows, rng.permutation(len(rows))))
    return windows


def _shuffled_features(store: FeatureStore, windows, batch: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(rows, features) batches. Images left over from one window start the next batch."""
    rest_rows, rest = np.empty(0, np.int64), None
    for (rows, order), features in _prefetch(windows, lambda w: store.read(store.first + w[0]), workers=1, ahead=1):
        used = 0
        if rest is not None and len(rest_rows):
            used = min(batch - len(rest_rows), len(order))
            rest_rows = np.concatenate([rest_rows, rows[order[:used]]])
            rest = np.concatenate([rest, features[order[:used]]])
            if len(rest_rows) < batch:
                continue
            yield rest_rows, rest
        while used + batch <= len(order):
            chosen = order[used:used + batch]
            yield rows[chosen], features[chosen]
            used += batch
        rest_rows, rest = rows[order[used:]], features[order[used:]]


def train_batches(data: CaptionData, root: Path, cfg: Config, epoch: int) -> Iterator[tuple]:
    """One epoch of (features, captions, rows). The order depends only on the seed and the epoch."""
    store = FeatureStore(data, root, cfg.encoder, "train", cfg.train_images)
    if store.count < cfg.batch_images:
        raise ValueError(f"batch_images={cfg.batch_images} is larger than the {store.count} training images")
    rng = np.random.default_rng([cfg.seed, epoch])
    windows = _shuffled_windows(store.count, rng)
    # Images with more than 5 captions show a different 5 each epoch: a random run of k captions,
    # wrapping around when an image has fewer than k.
    offset = (rng.random(store.count) * data.counts[: store.count]).astype(np.int64)
    k = np.arange(cfg.captions_per_image)
    for rows, features in _ahead(_shuffled_features(store, windows, cfg.batch_images)):
        picks = (k[None] + offset[rows, None]) % data.counts[rows, None]
        captions = data.table[rows[:, None], picks]
        assert captions.shape[-1] == SEQ_LEN + 1
        yield features, captions, rows
    store.close()


# Training steps ----------------------------------------------------------------------------------

class TorchSteps:
    def __init__(self, engine: TorchEngine, cfg: Config, model, optimizer, data: CaptionData, root: Path):
        self.engine, self.cfg, self.model, self.optimizer = engine, cfg, model, optimizer
        self.data, self.root = data, root
        self._parameters = [v.value for v in model.trainable_variables]
        # The small models fit into 8 GB in one piece, which halves the number of GPU calls.
        small = cfg.decoder == "single" and BACKBONES[cfg.encoder].regions <= 64
        self._part = 2 * engine.part_images if engine.kind == "cuda" and small else engine.part_images
        self.waited = 0.0  # seconds spent waiting for data; close to zero when the disk keeps up

    def _batches(self, epoch: int) -> Iterator[tuple]:
        batches = train_batches(self.data, self.root, self.cfg, epoch)
        while True:
            began = time.monotonic()
            batch = next(batches, None)
            self.waited += time.monotonic() - began
            if batch is None:
                return
            yield batch

    def _seed(self, step: int) -> tuple[int, int]:
        return self.cfg.seed * 1_000_000, step

    def _parts(self, images: int):
        size = self._part
        return [slice(i, min(i + size, images)) for i in range(0, images, size)]

    def _update(self) -> None:
        """Clip the global norm of the summed gradients, then update."""
        with torch.no_grad():
            gradients = [p.grad for p in self._parameters]
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
            scale = self.cfg.clip_norm / torch.clamp(norm, min=self.cfg.clip_norm)
            self.optimizer.apply([g * scale for g in gradients], self.model.trainable_variables)
            for p in self._parameters:
                p.grad = None

    def supervised_step(self, features: torch.Tensor, captions: torch.Tensor, step: int, feed_back: float) -> torch.Tensor:
        cfg, images, k = self.cfg, features.shape[0], captions.shape[1]
        share = (captions[:, :, 1:] != PAD).sum()
        total = torch.zeros((), device=self.engine.device)
        for n, part in enumerate(self._parts(images)):
            words = captions[part].reshape(-1, captions.shape[-1])
            logits, alphas = self.model(features[part], words[:, :-1], seed=fold(self._seed(step), 1000 * n),
                                        feed_back=feed_back, scheduled=cfg.scheduled_sampling > 0)
            loss = caption_loss(logits, alphas, words[:, 1:], cfg.label_smoothing, cfg.attention_reg, share,
                                image_share=words.shape[0] / (images * k))
            loss.backward()
            total += loss.detach()
        self._update()
        return total

    def supervised_epoch(self, epoch: int, steps: int, feed_back: float, after: Callable[[int], None]) -> float:
        """Mean loss. `after(n)` is called whenever another n steps are done."""
        first = int(self.optimizer.iterations)
        running, total, waiting = torch.zeros((), device=self.engine.device), 0.0, 0
        for i, (features, captions, _rows) in enumerate(self._batches(epoch)):
            running += self.supervised_step(self.engine.tensor(features), self.engine.tensor(captions), first + i, feed_back)
            waiting += 1
            if waiting == CHUNK or i + 1 == steps:
                total += float(running)
                running.zero_()
                if not np.isfinite(total):
                    raise FloatingPointError(f"The loss became {total} in epoch {epoch + 1}. Lower the learning rate.")
                after(waiting)
                waiting = 0
        return total / steps

    def reinforce_epoch(self, epoch: int, reward, after: Callable[[int], None]) -> float:
        """Mean reward of the sampled captions."""
        cfg, first, rewards = self.cfg, int(self.optimizer.iterations), []
        for i, (features, _captions, rows) in enumerate(self._batches(epoch)):
            features = self.engine.tensor(features)
            with torch.no_grad():
                sampled = torch.cat([roll_out(self.model, features[part], cfg.scst_samples, fold(self._seed(first + i), 1000 * n))[0]
                                     for n, part in enumerate(self._parts(len(rows)))])
            advantage, mean = reward(rows, sampled.cpu().numpy())
            rewards.append(mean)
            advantage, share, k = self.engine.tensor(advantage), (sampled != PAD).sum(), cfg.scst_samples
            for part in self._parts(len(rows)):
                chosen = slice(part.start * k, part.stop * k)
                words = sampled[chosen]
                inputs = torch.cat([torch.full_like(words[:, :1], BOS), words[:, :-1]], 1)
                # No dropout: the gradient must belong to the same policy that drew the samples.
                logits, _ = self.model(features[part], inputs)
                policy_loss(mask_sequence_logits(logits), words, advantage[chosen], share).backward()
            self._update()
            if len(rewards) % CHUNK == 0:
                after(CHUNK)
        after(len(rewards) % CHUNK)
        return float(np.mean(rewards))


def detect() -> TorchEngine:
    return TorchEngine()
