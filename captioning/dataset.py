"""The fixed COCO split and caption tables shared by every experiment.

`prepare_captions` turns Karpathy's `dataset_coco.json` into four small files:

* `splits.json`     image ids per split, in the row order used everywhere else
* `vocab.json`      words seen at least `min_count` times in the full training split
* `captions.npz`    encoded captions per row
* `references.json` raw reference captions for validation and test

Training images are ordered by a hash of their id, so "the first 30,000 rows" is a fixed random
subset, and the full split simply continues after it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .text import BOS, EOS, PAD, Vocabulary, tokenize

MAX_WORDS = 20
SEQ_LEN = MAX_WORDS + 1  # words plus the end token
KARPATHY_SIZES = {"train": 113_287, "val": 5_000, "test": 5_000}
SUBSET_SEED = 2026


def _order_key(coco_id: int) -> str:
    return hashlib.sha256(f"{SUBSET_SEED}:{coco_id}".encode()).hexdigest()


def prepare_captions(karpathy_json: Path, out_dir: Path, min_count: int = 5,
                     expected_sizes: dict[str, int] | None = KARPATHY_SIZES) -> dict:
    """Write the split, vocabulary and caption tables. Returns a short summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = json.loads(Path(karpathy_json).read_text())["images"]

    by_split: dict[str, dict[int, list[str]]] = {"train": {}, "val": {}, "test": {}}
    for img in images:
        # "restval" is the part of val2014 that the Karpathy split adds to training.
        split = "train" if img["split"] == "restval" else img["split"]
        by_split[split][int(img["cocoid"])] = [s["raw"].strip() for s in img["sentences"]]

    sizes = {k: len(v) for k, v in by_split.items()}
    if expected_sizes and sizes != expected_sizes:
        raise ValueError(f"Split sizes {sizes} differ from the Karpathy split {expected_sizes}")

    order = {
        "train": sorted(by_split["train"], key=_order_key),
        "val": sorted(by_split["val"]),
        "test": sorted(by_split["test"]),
    }
    words = {i: [tokenize(c) for c in caps] for s in by_split.values() for i, caps in s.items()}
    vocab = Vocabulary.build((c for i in order["train"] for c in words[i]), min_count)

    rows = [i for s in ("train", "val", "test") for i in order[s]]
    most = max(len(words[i]) for i in rows)
    # Layout of one caption: <bos> w1 ... wn <eos> <pad>...  (SEQ_LEN + 1 ids)
    table = np.full((len(rows), most, SEQ_LEN + 1), PAD, np.int32)
    counts = np.zeros(len(rows), np.int32)
    for r, coco_id in enumerate(rows):
        caps = [vocab.encode(c) for c in words[coco_id] if c]
        counts[r] = len(caps)
        for k, ids in enumerate(caps):
            # A caption cut at 20 words gets no end token: the sentence did not end there.
            ids = ids[:MAX_WORDS] + ([EOS] if len(ids) <= MAX_WORDS else [])
            table[r, k, 0] = BOS
            table[r, k, 1:1 + len(ids)] = ids

    split_text = json.dumps(order)
    summary = {
        "sizes": sizes,
        "vocabulary": len(vocab),
        "min_count": min_count,
        "split_hash": hashlib.sha256(split_text.encode()).hexdigest()[:12],
        "unknown_word_rate_train": round(float(
            np.mean([w not in vocab.index for i in order["train"] for c in words[i] for w in c])), 5),
    }
    (out_dir / "splits.json").write_text(split_text)
    vocab.save(out_dir / "vocab.json")
    np.savez_compressed(out_dir / "captions.npz", coco_ids=np.array(rows, np.int64), table=table, counts=counts)
    references = {s: {str(i): by_split[s][i] for i in order[s]} for s in ("val", "test")}
    (out_dir / "references.json").write_text(json.dumps(references))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


@dataclass
class CaptionData:
    """Everything about the captions, loaded from the prepared directory."""

    directory: Path
    splits: dict[str, list[int]]
    vocab: Vocabulary
    coco_ids: np.ndarray  # (rows,)
    table: np.ndarray  # (rows, captions, SEQ_LEN + 1)
    counts: np.ndarray  # (rows,)
    summary: dict

    @classmethod
    def load(cls, directory: Path) -> "CaptionData":
        directory = Path(directory)
        with np.load(directory / "captions.npz") as z:
            arrays = {k: z[k] for k in ("coco_ids", "table", "counts")}
        return cls(directory=directory,
                   splits=json.loads((directory / "splits.json").read_text()),
                   vocab=Vocabulary.load(directory / "vocab.json"),
                   summary=json.loads((directory / "summary.json").read_text()), **arrays)

    def rows(self, split: str, limit: int | None = None) -> range:
        """Global row numbers of a split; `limit` keeps the first rows (the nested subset)."""
        start = {"train": 0, "val": len(self.splits["train"]),
                 "test": len(self.splits["train"]) + len(self.splits["val"])}[split]
        n = len(self.splits[split])
        return range(start, start + (n if limit is None else min(n, limit)))

    def references(self, split: str) -> dict[int, list[str]]:
        raw = json.loads((self.directory / "references.json").read_text())[split]
        return {int(k): v for k, v in raw.items()}
