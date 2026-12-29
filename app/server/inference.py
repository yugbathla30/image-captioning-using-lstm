"""From a photo to a caption with ONNX Runtime and NumPy only.

`search` follows `captioning/search.py` step by step. The tests compare both on the trained models.
"""
from __future__ import annotations

import functools
import json
import logging
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
except ImportError:  # only photos from iPhones need it
    pass
else:
    register_heif_opener()

log = logging.getLogger("captions")

PAD, BOS, EOS, UNK = 0, 1, 2, 3
MAX_STEPS = 21  # 20 words and the end token, as in training
STORED_SIZE = 384  # the photos were stored at this size for training
NEVER = -1e9
DANGLING = "a an the of with in on at to and or for by from is are its his her their next near".split()


class BadPhoto(ValueError):
    """The upload is not a photo this app can read."""


# Photos ------------------------------------------------------------------------------------------

def read_photo(data: bytes, max_pixels: int = 50_000_000) -> np.ndarray:
    """RGB photo, turned upright."""
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > max_pixels:
                raise BadPhoto("This photo is too large. Please use one below 50 megapixels.")
            image.draft("RGB", (2048, 2048))  # large JPEGs are decoded at a reduced size
            photo = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except BadPhoto:
        raise
    except Exception as error:
        raise BadPhoto("This file could not be read as a photo. JPEG, PNG, WebP and HEIC work.") from error
    if min(photo.shape[:2]) < 16:
        raise BadPhoto("This photo is too small.")
    return photo


def to_jpeg(data: bytes, longest: int = 1600) -> bytes:
    """The photo in a format that every browser shows, not larger than the page needs."""
    image = Image.fromarray(read_photo(data))
    image.thumbnail((longest, longest))
    file = BytesIO()
    image.save(file, "JPEG", quality=92)
    return file.getvalue()


@functools.cache
def _shrink_weights(size: int) -> np.ndarray:
    """Bilinear resizing with antialiasing as a matrix (size, 384), the same as in TensorFlow and PyTorch."""
    scale = STORED_SIZE / size
    distance = np.abs(np.arange(STORED_SIZE)[None] + 0.5 - (np.arange(size)[:, None] + 0.5) * scale) / scale
    weights = np.maximum(0.0, 1.0 - distance)
    return (weights / weights.sum(1, keepdims=True)).astype(np.float32)


def prepare(photo: np.ndarray, size: int) -> np.ndarray:
    """The two resizing steps of the training pipeline: to a 384 px square, then to the encoder's input size."""
    shrink = min(photo.shape[:2]) >= STORED_SIZE
    square = cv2.resize(photo, (STORED_SIZE, STORED_SIZE), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    if size != STORED_SIZE:
        w = _shrink_weights(size)
        square = np.einsum("yr,rcd,xc->yxd", w, square.astype(np.float32), w, optimize=True).round().clip(0, 255).astype(np.uint8)
    return square[None]


# Models ------------------------------------------------------------------------------------------

def open_session(path: Path, device: str = "auto") -> ort.InferenceSession:
    """`auto` takes an NVIDIA GPU if onnxruntime-gpu is installed and the GPU answers, and the CPU otherwise."""
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False  # hand memory back after each photo
    options.log_severity_level = 3
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()  # the CUDA libraries that were installed with pip
        try:
            return ort.InferenceSession(str(path), options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        except Exception as error:  # an old driver, or a GPU without enough memory
            log.warning("The GPU could not be used, so the CPU is. %s", error)
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def device_name(session: ort.InferenceSession) -> str:
    return "GPU" if session.get_providers()[0] == "CUDAExecutionProvider" else "CPU"


@dataclass(frozen=True)
class Settings:
    beam: int = 5
    length_penalty: float = 0.0
    block_trigrams: bool = False
    complete_endings: bool = False


GREEDY = Settings(beam=1)


class Vocabulary:
    def __init__(self, path: Path):
        self.words = ["<pad>", "<bos>", "<eos>", "<unk>"] + json.loads(Path(path).read_text())
        index = {w: i for i, w in enumerate(self.words)}
        self.dangling = np.zeros(len(self.words), bool)
        self.dangling[[index[w] for w in DANGLING if w in index]] = True


class Decoder:
    """The recurrent half of a model: grid features in, words and attention out."""

    def __init__(self, folder: Path, device: str = "auto"):
        graph = json.loads((folder / "graph.json").read_text())
        self.memory, self.state = graph["memory"], graph["state"]
        self._start, self._step = (open_session(folder / f"{n}.onnx", device) for n in ("start", "step"))

    def start(self, features: np.ndarray, beams: int) -> tuple[dict, dict]:
        values = dict(zip(self.memory + self.state, self._start.run(None, {"features": features})))
        values = {k: np.repeat(v, beams, 0) for k, v in values.items()}
        return {k: values[k] for k in self.memory}, {k: values[k] for k in self.state}

    def step(self, words: np.ndarray, memory: dict, state: dict) -> tuple[np.ndarray, np.ndarray, dict]:
        logits, attention, *new = self._step.run(None, {"words": words.astype(np.int32), **memory, **state})
        return logits, attention, dict(zip(self.state, new))


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def search(decoder: Decoder, features: np.ndarray, vocab: Vocabulary, settings: Settings) -> tuple[list[str], np.ndarray]:
    """Beam search (beam 1 = greedy). Returns the words and the attention of each word, (words, regions)."""
    k, v = settings.beam, len(vocab.words)
    memory, state = decoder.start(features, k)
    scores = np.full(k, NEVER, np.float32)
    scores[0] = 0.0  # all beams start identical, so only the first may be expanded
    lengths, finished = np.zeros(k, np.float32), np.zeros(k, bool)
    words, looks = np.zeros((k, 0), np.int64), np.zeros((k, 0, 0), np.float32)
    penalty = lambda n: ((5.0 + n) / 6.0) ** settings.length_penalty  # noqa: E731

    for t in range(MAX_STEPS):
        last = words[:, -1] if t else np.full(k, BOS)
        logits, attention, state = decoder.step(last, memory, state)
        logits[:, [PAD, BOS, UNK] + ([EOS] if t == 0 else [])] += NEVER
        logp = _log_softmax(logits)
        for b in np.flatnonzero(~finished):
            if settings.block_trigrams and t:
                if last[b] > UNK:
                    logp[b, last[b]] += NEVER  # the same word twice in a row
                for j in range(t - 2):
                    if words[b, j] == words[b, t - 2] and words[b, j + 1] == last[b]:
                        logp[b, words[b, j + 2]] += NEVER
            if settings.complete_endings and t and vocab.dangling[last[b]]:
                logp[b, EOS] += NEVER
        logp[finished] = NEVER  # a finished beam stays as it is
        logp[finished, PAD] = 0.0

        totals = scores[:, None] + logp
        lengths = lengths + ~finished
        ranked = (totals / penalty(lengths)[:, None]).ravel()
        best = np.argsort(-ranked, kind="stable")[:k] if k > 1 else np.array([ranked.argmax()])
        parent, choice = best // v, best % v
        scores, lengths = totals.ravel()[best], lengths[parent]
        finished = finished[parent] | (choice == EOS)
        words = np.concatenate([words[parent], choice[:, None]], 1)
        looks = np.concatenate([looks[parent], attention[parent][:, None]], 1) if t else attention[parent][:, None]
        state = {name: x[parent] for name, x in state.items()}
        if finished.all():
            break

    # Prefer captions that ended; one cut off at the length limit is used only if none did.
    winner = int(np.argmax(scores / penalty(lengths) + np.where(finished, 0.0, NEVER / 2)))
    ids = [int(i) for i in words[winner]]
    ids = ids[: ids.index(EOS)] if EOS in ids else ids
    return [vocab.words[i] for i in ids], looks[winner, : len(ids)]


def join_words(words: list[str]) -> str:
    """Tokens to readable text: "a man 's dog" becomes "a man's dog"."""
    text = " ".join(words)
    for part in ("'s", "n't", "'re", "'ve", "'ll", "'d", "'m"):
        text = text.replace(f" {part}", part)
    return text


class Stopwatch:
    def __init__(self):
        self.times: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.times[name], self._last = 1000 * (now - self._last), now
