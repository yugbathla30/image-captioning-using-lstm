"""One-off conversion of COCO JPEGs into resized TFRecords.

Reads from COCO zip files or from folders (Kaggle cards) and handles both naming schemes,
`COCO_val2014_000000000042.jpg` and `000000000042.jpg`. Images are stretched to a square without
cropping, so a position in the feature grid maps linearly back to the original photo.
"""
from __future__ import annotations

import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from typing import Callable

import cv2
import numpy as np

from .dataset import CaptionData

SHARD_ROWS = 1000
STORED_SIZE = 384
_NUMBER = re.compile(r"(\d{12})\.jpg$")
_FOLDERS = ("train2017", "val2017", "train2014", "val2014")


class ImageSource:
    """Finds a COCO image by id inside zip files and folders."""

    def __init__(self, locations: list[Path]):
        self._zips: list[tuple[Path, dict[int, str]]] = []
        self._folders: list[tuple[Path, str]] = []
        self._thread = local()
        for loc in map(Path, locations):
            if loc.suffix == ".zip":
                with zipfile.ZipFile(loc) as z:
                    names = {int(m.group(1)): n for n in z.namelist() if (m := _NUMBER.search(n))}
                self._zips.append((loc, names))
            else:
                self._add_folders(loc)
        if not self._zips and not self._folders:
            raise FileNotFoundError(f"No COCO images found in {locations}")

    def _add_folders(self, root: Path) -> None:
        # Look only at directories: listing 120,000 files on a network mount is slow.
        for current, dirs, _ in os.walk(root):
            depth = len(Path(current).relative_to(root).parts)
            for d in list(dirs):
                if d in _FOLDERS:
                    prefix = f"COCO_{d}_" if d.endswith("2014") else ""
                    self._folders.append((Path(current) / d, prefix))
                    dirs.remove(d)
            if depth >= 4:
                dirs.clear()

    def read(self, coco_id: int) -> bytes:
        for folder, prefix in self._folders:
            try:
                return (folder / f"{prefix}{coco_id:012d}.jpg").read_bytes()
            except FileNotFoundError:
                continue
        for i, (path, names) in enumerate(self._zips):
            if coco_id in names:
                # One handle per thread: ZipFile reads are not safe to share.
                handles = self._thread.__dict__.setdefault("zips", {})
                if i not in handles:
                    handles[i] = zipfile.ZipFile(path)
                return handles[i].read(names[coco_id])
        raise FileNotFoundError(f"COCO image {coco_id} is not in any of the given locations")


def resize_square(image: np.ndarray, size: int) -> np.ndarray:
    """Stretch to size x size, averaging when shrinking so fine texture does not alias."""
    shrink = min(image.shape[:2]) >= size
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def _convert(source: ImageSource, row: int, coco_id: int) -> bytes:
    import tensorflow as tf

    image = cv2.imdecode(np.frombuffer(source.read(coco_id), np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"COCO image {coco_id} could not be decoded")
    ok, jpeg = cv2.imencode(".jpg", resize_square(image, STORED_SIZE), [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    ints = {"row": row, "coco_id": coco_id, "height": image.shape[0], "width": image.shape[1]}
    feature = {k: tf.train.Feature(int64_list=tf.train.Int64List(value=[v])) for k, v in ints.items()}
    feature["jpeg"] = tf.train.Feature(bytes_list=tf.train.BytesList(value=[jpeg.tobytes()]))
    return tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString()


def shard_rows(data: CaptionData, split: str, limit: int | None = None) -> list[range]:
    """Row ranges of the shards that cover the first `limit` rows. Shards are always complete, so
    the subset's files stay valid when the full split is added later."""
    rows = data.rows(split)
    return [rows[i:i + SHARD_ROWS] for i in range(0, len(data.rows(split, limit)), SHARD_ROWS)]


def shard_path(directory: Path, split: str, index: int, suffix: str = ".tfrecord") -> Path:
    return Path(directory) / f"{split}-{index:05d}{suffix}"


def convert_images(data: CaptionData, source: ImageSource, out_dir: Path, train_images: int | None,
                   workers: int | None = None, log: Callable[[str], None] = print) -> None:
    """Write every missing shard. Finished shards are skipped, so this can be rerun after a stop."""
    import tensorflow as tf  # only the conversion needs it; `records.py` reads the files without

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(shard_path(out_dir, split, i), rows)
            for split, limit in (("val", None), ("test", None), ("train", train_images))
            for i, rows in enumerate(shard_rows(data, split, limit))]
    todo = [(p, r) for p, r in jobs if not p.exists()]
    log(f"{len(jobs) - len(todo)} of {len(jobs)} image shards already done")
    start, done = time.time(), 0
    with ThreadPoolExecutor(workers or 2 * (os.cpu_count() or 2)) as pool:
        for n, (path, rows) in enumerate(todo, 1):
            partial = path.with_suffix(".partial")
            with tf.io.TFRecordWriter(str(partial)) as writer:
                for example in pool.map(lambda r: _convert(source, r, int(data.coco_ids[r])), rows):
                    writer.write(example)
            partial.rename(path)
            done += len(rows)
            if n % 5 == 0 or n == len(todo):
                log(f"shard {n}/{len(todo)}  {done / (time.time() - start):.0f} images/s")
