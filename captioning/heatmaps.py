"""Word-by-word attention maps in the coordinates of the original photo."""
from __future__ import annotations

import json
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from .dataset import CaptionData
from .images import SHARD_ROWS, shard_path
from .records import parse_example, read_records


def attention_to_image(alpha: np.ndarray, width: int, height: int) -> np.ndarray:
    """Upsample one word's attention, (regions,) or (grid, grid), to (height, width) in 0..1.

    The encoder sees the whole photo stretched to a square, so grid cell (r, c) covers rows
    r/grid..(r+1)/grid and columns c/grid..(c+1)/grid of the original. `cv2.resize` aligns cell
    centres the same way.
    """
    grid = int(round(alpha.size**0.5))
    cells = alpha.reshape(grid, grid).astype(np.float32)
    heat = cv2.resize(cells, (width, height), interpolation=cv2.INTER_LINEAR)
    low, high = float(heat.min()), float(heat.max())
    return (heat - low) / (high - low) if high - low > 1e-8 else np.zeros_like(heat)


def spotlight(image: np.ndarray, heat: np.ndarray, floor: float = 0.32) -> np.ndarray:
    """Dim the photo everywhere except where the model looked."""
    light = floor + (1.0 - floor) * heat[..., None]
    return np.clip(image.astype(np.float32) * light, 0, 255).astype(np.uint8)


def load_stored_image(data: CaptionData, image_dir: Path, coco_id: int) -> np.ndarray:
    """RGB photo from the TFRecords, stretched back to its original width and height."""
    split = next(s for s, ids in data.splits.items() if coco_id in set(ids))
    position = data.splits[split].index(coco_id)
    path = shard_path(image_dir, split, position // SHARD_ROWS)
    record = parse_example(next(islice(read_records(path), position % SHARD_ROWS, None)))
    assert record["coco_id"] == coco_id
    image = cv2.imdecode(np.frombuffer(record["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    size = record["width"], record["height"]
    return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def join_words(words: list[str]) -> str:
    """Tokens to readable text: "a man 's dog" becomes "a man's dog"."""
    text = " ".join(words)
    for part in ("'s", "n't", "'re", "'ve", "'ll", "'d", "'m"):
        text = text.replace(f" {part}", part)
    return text


def draw_caption(image: np.ndarray, words: list[str], alpha: np.ndarray, path: Path, columns: int = 5) -> None:
    """Static figure: the photo with its caption, then one spotlight per word."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height, width = image.shape[:2]
    panels = len(words) + 1
    rows = -(-panels // columns)
    size = 2.6
    figure, axes = plt.subplots(rows, columns, figsize=(size * columns, (size * height / width + 0.35) * rows + 0.4),
                                squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    axes.flat[0].imshow(image)
    axes.flat[0].set_title("photo", fontsize=11)
    for axis, word, weights in zip(list(axes.flat)[1:], words, alpha):
        axis.imshow(spotlight(image, attention_to_image(weights, width, height)))
        axis.set_title(word, fontsize=11)
    figure.suptitle(join_words(words), fontsize=13)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def save_overlay(image: np.ndarray, words: list[str], alpha: np.ndarray, coco_id: int, path: Path) -> None:
    """Reusable data for the web app: words, the raw attention grid and the photo's size."""
    grid = int(round(alpha.shape[1] ** 0.5))
    np.savez_compressed(path, attention=alpha.reshape(-1, grid, grid).astype(np.float16), meta=np.array(json.dumps(
        {"coco_id": coco_id, "words": words, "width": image.shape[1], "height": image.shape[0], "grid": grid})))
