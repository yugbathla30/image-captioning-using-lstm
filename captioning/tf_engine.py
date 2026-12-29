"""TensorFlow engine: 8 TPU chips or T4 GPUs on Kaggle, or CPU.

An engine knows the hardware. It extracts features, runs training steps and decodes splits; the
training loop itself (`train.py`) is the same for every engine.

On a machine with two T4s, every experiment gets a GPU of its own (`gpus.py`), so this file trains
either on one device, or on the chips of a TPU.
"""
from __future__ import annotations

import gc
import glob
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

import keras
import numpy as np
import tensorflow as tf

from .config import Config
from .dataset import SEQ_LEN, CaptionData
from .encoders import BACKBONES, build_encoder, feature_dir
from .images import SHARD_ROWS, STORED_SIZE, shard_path, shard_rows
from .decoder import flatten_steps
from .losses import caption_loss, caption_loss_without_padding, policy_loss
from .search import SearchSettings, generate, mask_flat_logits, mask_sequence_logits, roll_out
from .text import BOS, PAD

CHUNK = 50  # steps run on the device between two looks from the host


@dataclass(frozen=True)
class TFEngine:
    strategy: tf.distribute.Strategy
    kind: str  # "tpu", "gpu" or "cpu"
    suffix = ".tfrecord"  # file type of the feature shards

    @property
    def replicas(self) -> int:
        return self.strategy.num_replicas_in_sync

    @property
    def hardware(self) -> str:
        name = self.kind.upper()
        if self.kind == "gpu" and (gpus := tf.config.list_physical_devices("GPU")):
            name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", name)
        return name if self.replicas == 1 else f"{name} x{self.replicas}"

    @property
    def decoder_policy(self) -> str:
        """Number format for training: a T4 multiplies float16 matrices many times faster than float32."""
        if self.kind == "gpu" and self.replicas > 1:
            return "float32"  # that path has no loss scaling
        return {"tpu": "mixed_bfloat16", "gpu": "mixed_float16", "cpu": "float32"}[self.kind]

    @property
    def search_policy(self) -> str:
        """Number format for the final captions. Full precision, except on a TPU."""
        return "mixed_bfloat16" if self.kind == "tpu" else "float32"

    @property
    def encoder_policy(self) -> str:
        return {"tpu": "mixed_bfloat16", "gpu": "mixed_float16", "cpu": "float32"}[self.kind]

    @property
    def feature_dtype(self) -> tf.DType:
        """Type of cached features when they are sent to the device. TPUs have no fast float16."""
        return tf.bfloat16 if self.kind == "tpu" else tf.float16

    @property
    def image_dtype(self) -> str:
        """Type of images sent to the encoder. bfloat16 holds 0-255 exactly."""
        return "bfloat16" if self.kind == "tpu" else "uint8"

    def scope(self):
        return self.strategy.scope()

    def compiled(self, function):
        """XLA-compile a per-device step.

        Only needed on a single device. TPUs compile the surrounding `tf.function` anyway, and XLA
        cannot compile sums across several GPUs.
        """
        return tf.function(function, jit_compile=True) if self.replicas == 1 else function

    def steps(self, cfg: Config, model, optimizer, data: CaptionData, root: Path) -> "TFSteps | OneDeviceSteps":
        kind = OneDeviceSteps if self.replicas == 1 else TFSteps
        return kind(self, cfg, model, optimizer, data, root)

    def decoder(self, model, data: CaptionData, root: Path, encoder: str) -> Callable[..., Iterator]:
        """A function (split, settings, limit) that yields (words, attention, rows) as NumPy batches."""
        functions: dict[SearchSettings, Callable] = {}
        batch = 100 if self.kind == "gpu" else 32 * self.replicas
        local = self.strategy.experimental_local_results

        def function_for(settings: SearchSettings) -> Callable:
            """The length penalty is an input, so trying several does not compile the search again."""
            if settings not in functions:
                @self.compiled
                def one(features, penalty):
                    return generate(model, features, replace(settings, length_penalty=penalty), data.vocab)

                @tf.function
                def everywhere(features, penalty):
                    return self.strategy.run(one, args=(features, penalty))

                functions[settings] = everywhere
            return functions[settings]

        def run(split: str, settings: SearchSettings, limit: int | None = None, with_attention: bool = False):
            function = function_for(replace(settings, length_penalty=0.0))
            penalty = tf.constant(settings.length_penalty, tf.float32)
            ds = eval_dataset(data, root, encoder, split, batch, limit, self.feature_dtype)
            for features, rows in self.strategy.experimental_distribute_dataset(ds):
                words, alphas = function(features, penalty)
                for w, a, r in zip(local(words), local(alphas), local(rows)):
                    yield w.numpy(), a.numpy() if with_attention else None, r.numpy()

        return run

    def extract(self, name: str, weights: str | None, todo: list[tuple[Path, Path, int]], log) -> None:
        """Write one feature shard per image shard."""
        spec = BACKBONES[name]
        with self.scope():
            encoder = build_encoder(name, weights, self.encoder_policy, self.image_dtype, self.feature_dtype.name)

        @self.compiled
        def forward(images):
            return encoder(images, training=False)

        @tf.function
        def distributed(images):
            return self.strategy.run(forward, args=(images,))

        ds = _image_dataset([str(src) for src, _, _ in todo], spec.input_size, 32 * self.replicas, self.image_dtype)
        local = self.strategy.experimental_local_results
        sizes = iter(todo)
        writer, partial, target, left = None, None, None, 0
        start, done, total = time.time(), 0, sum(n for _, _, n in todo)
        for images, rows in self.strategy.experimental_distribute_dataset(ds):
            # Converted in NumPy: TPUs may not support float16 at all.
            features = np.concatenate([f.numpy().astype(np.float16) for f in local(distributed(images))])
            for feature, row in zip(features, np.concatenate([r.numpy() for r in local(rows)])):
                if row < 0:
                    continue
                if left == 0:
                    _, target, left = next(sizes)
                    partial = target.with_suffix(".partial")
                    writer = tf.io.TFRecordWriter(str(partial))
                writer.write(tf.train.Example(features=tf.train.Features(feature={
                    "row": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(row)])),
                    "x": tf.train.Feature(bytes_list=tf.train.BytesList(value=[feature.tobytes()])),
                })).SerializeToString())
                left -= 1
                done += 1
                if left == 0:
                    writer.close()
                    partial.rename(target)
                    if done % (10 * SHARD_ROWS) < SHARD_ROWS or done == total:
                        log(f"{name}: {done}/{total} images  {done / (time.time() - start):.0f} images/s")
        # Training runs next in the same process and needs the memory.
        del encoder, forward, distributed
        keras.backend.clear_session()
        gc.collect()


# Training steps ----------------------------------------------------------------------------------

class TFSteps:
    """Training on several devices at once: the chips of a TPU."""

    def __init__(self, engine: TFEngine, cfg: Config, model, optimizer, data: CaptionData, root: Path):
        self.engine, self.cfg, self.model, self.optimizer = engine, cfg, model, optimizer
        self.data, self.root = data, root
        strategy, compiled = engine.strategy, engine.compiled

        @compiled
        def supervised(features, captions, feed_back):
            words = tf.reshape(captions, (-1, captions.shape[-1]))
            inputs, targets = words[:, :-1], words[:, 1:]
            share = self._token_share(targets)
            with tf.GradientTape() as tape:
                logits, alphas = model(features, inputs, seed=self._seed(), feed_back=feed_back,
                                       scheduled=cfg.scheduled_sampling > 0)
                loss = caption_loss(logits, alphas, targets, cfg.label_smoothing, cfg.attention_reg, share)
            self._apply(tape, loss)
            return loss

        @tf.function
        def supervised_loop(iterator, n, feed_back):
            total = tf.constant(0.0)
            for _ in tf.range(n):
                features, captions, _rows = next(iterator)
                loss = strategy.run(supervised, args=(features, captions, feed_back))
                total += strategy.reduce(tf.distribute.ReduceOp.MEAN, loss, axis=None)
            return total

        @compiled
        def draw(features):
            return roll_out(model, features, cfg.scst_samples, self._seed())[0]

        @compiled
        def reinforce(features, sampled, advantage):
            inputs = tf.concat([tf.fill([sampled.shape[0], 1], BOS), sampled[:, :-1]], 1)
            share = self._token_share(sampled)
            # No dropout: the gradient must belong to the same policy that drew the samples.
            with tf.GradientTape() as tape:
                logits, _ = model(features, inputs)
                loss = policy_loss(mask_sequence_logits(logits), sampled, advantage, share)
            self._apply(tape, loss)
            return loss

        self._supervised_loop = supervised_loop
        self._draw = tf.function(lambda features: strategy.run(draw, args=(features,)))
        self._reinforce = tf.function(lambda *args: strategy.run(reinforce, args=args))

    def _seed(self) -> tf.Tensor:
        replica = tf.cast(tf.distribute.get_replica_context().replica_id_in_sync_group, tf.int32)
        return tf.stack([self.cfg.seed * 1_000_000 + replica * 1000, tf.cast(self.optimizer.iterations, tf.int32)])

    def _token_share(self, words: tf.Tensor) -> tf.Tensor:
        count = tf.reduce_sum(tf.cast(words != PAD, tf.float32))
        context = tf.distribute.get_replica_context()
        return context.all_reduce(tf.distribute.ReduceOp.SUM, count) / self.engine.replicas

    def _apply(self, tape: tf.GradientTape, loss: tf.Tensor) -> None:
        """Average gradients over replicas, clip their global norm, then update.

        Keras clips before it sums across replicas, which would make clipping depend on the
        hardware. So the sum is done here first, and split again because Keras repeats it.
        """
        n = self.engine.replicas
        variables = [v.value for v in self.model.trainable_variables]
        # The word-vector gradient arrives as sparse rows; everything below needs a plain tensor.
        gradients = [tf.convert_to_tensor(g) for g in tape.gradient(loss, variables)]
        if n > 1:
            gradients = tf.distribute.get_replica_context().all_reduce(tf.distribute.ReduceOp.MEAN, gradients)
        gradients, _ = tf.clip_by_global_norm(gradients, self.cfg.clip_norm)
        self.optimizer.apply([g / n for g in gradients], self.model.trainable_variables)

    def _batches(self, epoch: int):
        ds, _ = train_dataset(self.data, self.root, self.cfg, epoch, self.engine.feature_dtype)
        return iter(self.engine.strategy.experimental_distribute_dataset(ds))

    def supervised_epoch(self, epoch: int, steps: int, feed_back: float, after: Callable[[int], None]) -> float:
        """Mean loss. `after(n)` is called whenever another n steps are done."""
        iterator, feed_back = self._batches(epoch), tf.constant(feed_back)
        total, done = 0.0, 0
        while done < steps:
            n = min(CHUNK, steps - done)
            total += float(self._supervised_loop(iterator, tf.constant(n), feed_back))
            done += n
            after(n)
            if not np.isfinite(total):
                raise FloatingPointError(f"The loss became {total} in epoch {epoch + 1}. Lower the learning rate.")
        return total / steps

    def reinforce_epoch(self, epoch: int, reward, after: Callable[[int], None]) -> float:
        """Mean reward of the sampled captions."""
        strategy = self.engine.strategy
        local = strategy.experimental_local_results
        rewards = []
        for features, _captions, rows in self._batches(epoch):
            sampled = self._draw(features)
            pairs = [reward(r.numpy(), s.numpy()) for r, s in zip(local(rows), local(sampled))]
            rewards.append(np.mean([m for _, m in pairs]))
            advantages = [tf.constant(a) for a, _ in pairs]
            advantage = advantages[0] if len(advantages) == 1 else \
                strategy.experimental_distribute_values_from_function(
                    lambda context: advantages[context.replica_id_in_sync_group])
            self._reinforce(features, sampled, advantage)
            if len(rewards) % CHUNK == 0:
                after(CHUNK)
        after(len(rewards) % CHUNK)
        return float(np.mean(rewards))


class LossScale:
    """Keeps float16 gradients in range.

    They become zero below about 6e-8, so the loss is multiplied by a large number first and the
    gradients are divided by it afterwards. If they overflow, the step is skipped and the number halved.
    """

    def __init__(self, start: float = 2.0**15, patience: int = 1000):
        # Not int32: TensorFlow keeps int32 variables on the CPU, where a compiled GPU step cannot reach them.
        self.value = tf.Variable(start, trainable=False, dtype=tf.float32)
        self.good_steps = tf.Variable(0, trainable=False, dtype=tf.int64)
        self.skipped = tf.Variable(0, trainable=False, dtype=tf.int64)
        self.patience = patience

    def passed(self) -> None:
        self.good_steps.assign_add(1)
        grow = self.good_steps >= self.patience
        self.value.assign(tf.where(grow, tf.minimum(self.value * 2, 2.0**24), self.value))
        self.good_steps.assign(tf.where(grow, tf.zeros_like(self.good_steps), self.good_steps))

    def failed(self) -> None:
        self.value.assign(tf.maximum(self.value / 2, 1.0))
        self.good_steps.assign(0)
        self.skipped.assign_add(1)


def usual_running(data: CaptionData, cfg: Config) -> tuple[int, ...]:
    """How many captions of a batch still have a word at each step, with room for unusual batches.

    Compiled steps need fixed sizes. Six standard deviations make a batch that does not fit very rare,
    and such a batch simply takes the full size.
    """
    rows = data.rows("train", cfg.train_images)
    lengths = (data.table[rows.start:rows.stop, :, 1:] != PAD).sum(-1)
    lengths = lengths[np.arange(lengths.shape[1])[None] < data.counts[rows.start:rows.stop, None]]
    size = cfg.batch_images * cfg.captions_per_image
    share = np.array([(lengths > t).mean() for t in range(SEQ_LEN)])
    need = size * share + 6 * np.sqrt(size * share * (1 - share)) + 8
    return tuple(int(n) for n in np.minimum(size, np.ceil(need / 8) * 8))


class OneDeviceSteps:
    """Training on one GPU (or the CPU). Each step is one XLA program that skips padded words."""

    def __init__(self, engine: TFEngine, cfg: Config, model, optimizer, data: CaptionData, root: Path):
        self.engine, self.cfg, self.model, self.optimizer = engine, cfg, model, optimizer
        self.data, self.root = data, root
        self._variables = [v.value for v in model.trainable_variables]
        self.scale = LossScale() if model.compute_dtype == "float16" else None
        self.waited = 0.0  # seconds spent waiting for data
        self._sizes = [usual_running(data, cfg)]
        self._programs: dict[tuple, Callable] = {}
        self._draw = tf.function(lambda x: roll_out(model, x, cfg.scst_samples, self._seed())[0], jit_compile=True)

    def _seed(self) -> tf.Tensor:
        return tf.stack([self.cfg.seed * 1_000_000, tf.cast(self.optimizer.iterations, tf.int32)])

    def _size_for(self, need: np.ndarray, rows: int) -> tuple[int, ...]:
        """The prepared size that this batch fits into."""
        usual = self._sizes[0]
        return usual if len(usual) == len(need) and (need <= np.array(usual)).all() else (rows,) * len(need)

    def _learn(self, loss_of: Callable[[], tf.Tensor]) -> tf.Tensor:
        """Compute the loss, clip the global norm of its gradients, then update the weights."""
        with tf.GradientTape() as tape:
            loss = loss_of()
            target = loss * self.scale.value if self.scale else loss
        # The word-vector gradient arrives as sparse rows; everything below needs a plain tensor.
        gradients = [tf.convert_to_tensor(g) for g in tape.gradient(target, self._variables)]
        if self.scale:
            gradients = [g / self.scale.value for g in gradients]
        gradients, norm = tf.clip_by_global_norm(gradients, self.cfg.clip_norm)
        update = lambda: self.optimizer.apply(gradients, self.model.trainable_variables)  # noqa: E731
        if self.scale:
            def good():
                update()
                self.scale.passed()

            tf.cond(tf.math.is_finite(norm), good, self.scale.failed)
        else:
            update()
        return loss

    def _supervised(self, running: tuple[int, ...]) -> Callable:
        cfg = self.cfg

        def step(features, words, owner, feed_back):
            targets = words[:, 1:]
            share = tf.reduce_sum(tf.cast(targets != PAD, tf.float32))

            def loss():
                logits, alphas = self.model(features, words[:, :-1], seed=self._seed(), feed_back=feed_back,
                                            scheduled=cfg.scheduled_sampling > 0, owner=owner, running=running)
                return caption_loss_without_padding(logits, alphas, targets, running, cfg.label_smoothing,
                                                    cfg.attention_reg, share)
            return self._learn(loss)

        return self._program("supervised", running, step)

    def _reinforce(self, running: tuple[int, ...]) -> Callable:
        def step(features, sampled, owner, advantage):
            inputs = tf.concat([tf.fill([sampled.shape[0], 1], BOS), sampled[:, :-1]], 1)
            words, gain = flatten_steps(sampled, running), tf.concat([advantage[:n] for n in running], 0)
            share = tf.reduce_sum(tf.cast(words != PAD, tf.float32))

            def loss():
                # No dropout: the gradient must belong to the same policy that drew the samples.
                logits, _ = self.model(features, inputs, owner=owner, running=running)
                return policy_loss(mask_flat_logits(logits, running[0]), words, gain, share)
            return self._learn(loss)

        return self._program("reinforce", running, step)

    def _program(self, kind: str, running: tuple[int, ...], step: Callable) -> Callable:
        if (kind, running) not in self._programs:
            self._programs[kind, running] = tf.function(step, jit_compile=True)
        return self._programs[kind, running]

    def _batches(self, epoch: int) -> Iterator[tuple]:
        """(features, captions sorted longest first, their images, captions per step, rows)"""
        ds, _ = train_dataset(self.data, self.root, self.cfg, epoch, self.engine.feature_dtype)
        k = self.cfg.captions_per_image

        def arrange(x, captions, rows):
            size = captions.shape[0] * k
            words = tf.reshape(captions, (size, captions.shape[-1]))
            lengths = tf.reduce_sum(tf.cast(words[:, 1:] != PAD, tf.int32), 1)
            order = tf.ensure_shape(tf.argsort(lengths, direction="DESCENDING", stable=True), (size,))
            need = tf.reduce_sum(tf.cast(lengths[None] > tf.range(words.shape[1] - 1)[:, None], tf.int32), 1)
            return x, tf.gather(words, order), order // k, need, rows

        batches = iter(ds.map(arrange, num_parallel_calls=2, deterministic=True).prefetch(4))
        while True:
            began = time.monotonic()
            batch = next(batches, None)
            self.waited += time.monotonic() - began
            if batch is None:
                return
            yield batch

    def supervised_epoch(self, epoch: int, steps: int, feed_back: float, after: Callable[[int], None]) -> float:
        """Mean loss. `after(n)` is called whenever another n steps are done."""
        total, losses, feed_back = 0.0, [], tf.constant(feed_back, tf.float32)
        for i, (features, words, owner, need, _rows) in enumerate(self._batches(epoch)):
            step = self._supervised(self._size_for(need.numpy(), words.shape[0]))
            losses.append(step(features, words, owner, feed_back))
            if len(losses) == CHUNK or i + 1 == steps:
                total += float(tf.add_n(losses))
                if not np.isfinite(total):
                    raise FloatingPointError(f"The loss became {total} in epoch {epoch + 1}. Lower the learning rate.")
                after(len(losses))
                losses = []
        return total / steps

    def reinforce_epoch(self, epoch: int, reward, after: Callable[[int], None]) -> float:
        """Mean reward of the sampled captions."""
        rewards = []
        for features, _words, _owner, _need, rows in self._batches(epoch):
            sampled = self._draw(features).numpy()
            advantage, mean = reward(rows.numpy(), sampled)
            rewards.append(mean)
            lengths = (sampled != PAD).sum(1)
            order = np.argsort(-lengths, kind="stable").astype(np.int32)
            need = (lengths[None] > np.arange(sampled.shape[1])[:, None]).sum(1)
            step = self._reinforce(self._size_for(need, len(sampled)))
            step(features, tf.constant(sampled[order]), tf.constant(order // self.cfg.scst_samples), tf.constant(advantage[order]))
            if len(rewards) % CHUNK == 0:
                after(CHUNK)
        after(len(rewards) % CHUNK)
        return float(np.mean(rewards))


# Input pipelines ---------------------------------------------------------------------------------

def resize_for_encoder(image: tf.Tensor, size: int) -> tf.Tensor:
    """Resize a stored uint8 image to the backbone's input size, keeping uint8."""
    if size == STORED_SIZE:
        return image
    resized = tf.image.resize(image, (size, size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8)


def _image_dataset(files: list[str], size: int, batch: int, dtype: str) -> tf.data.Dataset:
    spec = {"row": tf.io.FixedLenFeature([], tf.int64), "jpeg": tf.io.FixedLenFeature([], tf.string)}

    def parse(record):
        ex = tf.io.parse_single_example(record, spec)
        image = tf.io.decode_jpeg(ex["jpeg"], channels=3)
        image = tf.ensure_shape(resize_for_encoder(tf.ensure_shape(image, (STORED_SIZE, STORED_SIZE, 3)), size),
                                (size, size, 3))
        return tf.cast(image, dtype), tf.cast(ex["row"], tf.int32)

    ds = tf.data.TFRecordDataset(files).map(parse, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    # Pad the last batch so every batch has the same shape; padding rows are marked -1.
    pad = tf.data.Dataset.from_tensors((tf.zeros((size, size, 3), dtype), tf.constant(-1))).repeat(batch - 1)
    return ds.concatenate(pad).batch(batch, drop_remainder=True).prefetch(4)


def _shards(data: CaptionData, root: Path, encoder: str, split: str, limit: int | None) -> list[str]:
    paths = [shard_path(feature_dir(root, encoder), split, i) for i in range(len(shard_rows(data, split, limit)))]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} feature shards are missing, e.g. {missing[0]}. Run 'features' first.")
    return [str(p) for p in paths]


def _parser(encoder: str, dtype: tf.DType):
    spec = BACKBONES[encoder]
    schema = {"row": tf.io.FixedLenFeature([], tf.int64), "x": tf.io.FixedLenFeature([], tf.string)}

    def parse(record):
        ex = tf.io.parse_single_example(record, schema)
        x = tf.reshape(tf.io.decode_raw(ex["x"], tf.float16), (spec.regions, spec.dim))
        return tf.cast(x, dtype), tf.cast(ex["row"], tf.int32)

    return parse


def train_dataset(data: CaptionData, root: Path, cfg: Config, epoch: int,
                  dtype: tf.DType = tf.float16) -> tuple[tf.data.Dataset, int]:
    """One epoch of (features, captions, rows). The order depends only on the seed and the epoch."""
    limit = cfg.train_images
    files = _shards(data, root, cfg.encoder, "train", limit)
    n = len(data.rows("train", limit))
    steps = n // cfg.batch_images
    if steps == 0:
        raise ValueError(f"batch_images={cfg.batch_images} is larger than the {n} training images")
    # Images with more than 5 captions show a different 5 each epoch. All arrays fit easily in memory.
    table, counts = tf.constant(data.table[:n]), tf.constant(data.counts[:n])
    k = cfg.captions_per_image

    def join(x, row):
        draw = tf.random.stateless_uniform([], seed=tf.stack([cfg.seed * 100_003 + epoch, row]))
        count = counts[row]
        # A random run of k captions, wrapping around when an image has fewer than k.
        offset = tf.cast(draw * tf.cast(count, tf.float32), tf.int32)
        picks = tf.math.floormod(tf.range(k) + offset, count)
        return x, tf.ensure_shape(tf.gather(table[row], picks), (k, SEQ_LEN + 1)), row

    seed = cfg.seed * 1000 + epoch
    ds = tf.data.Dataset.from_tensor_slices(files).shuffle(len(files), seed=seed)
    ds = ds.interleave(tf.data.TFRecordDataset, cycle_length=min(16, len(files)), block_length=8,
                       num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    ds = ds.shuffle(min(n, 1024), seed=seed)  # shuffle serialized records, then decode
    ds = ds.map(_parser(cfg.encoder, dtype), num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    ds = ds.filter(lambda x, row: row < n)  # the last shard can hold rows beyond the subset
    ds = ds.map(join, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(cfg.batch_images, drop_remainder=True).take(steps).prefetch(tf.data.AUTOTUNE), steps


def eval_dataset(data: CaptionData, root: Path, encoder: str, split: str, batch: int,
                 limit: int | None = None, dtype: tf.DType = tf.float16) -> tf.data.Dataset:
    """(features, rows) in fixed order; the last batch is padded with rows of -1."""
    spec = BACKBONES[encoder]
    n = len(data.rows(split, limit))
    ds = tf.data.TFRecordDataset(_shards(data, root, encoder, split, limit)).take(n)
    ds = ds.map(_parser(encoder, dtype), num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    pad = tf.data.Dataset.from_tensors(
        (tf.zeros((spec.regions, spec.dim), dtype), tf.constant(-1))).repeat((-n) % batch)
    return ds.concatenate(pad).batch(batch, drop_remainder=True).prefetch(2)


# Hardware ------------------------------------------------------------------------------------------

def _on_tpu_machine() -> bool:
    return os.environ.get("ISTPUVM") == "1" or bool(glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*"))


def detect() -> TFEngine:
    tf.get_logger().setLevel("ERROR")  # one compiled function per search setting is intended
    if _on_tpu_machine():
        try:
            resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu="local")
            tf.config.experimental_connect_to_cluster(resolver)
            tf.tpu.experimental.initialize_tpu_system(resolver)
        except Exception as error:
            raise RuntimeError(
                "This machine has a TPU but TensorFlow cannot use it. Kaggle's TPU image ships "
                "tensorflow-cpu: run the first cells of notebooks/caption_train.ipynb, in a fresh session."
            ) from error
        return TFEngine(tf.distribute.TPUStrategy(resolver), "tpu")
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if len(gpus) > 1:
        return TFEngine(tf.distribute.MirroredStrategy(), "gpu")
    return TFEngine(tf.distribute.get_strategy(), "gpu" if gpus else "cpu")
