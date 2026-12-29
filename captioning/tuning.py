"""Choosing beam-search settings on the validation split."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

from .cider import CiderD
from .search import GREEDY, SearchSettings
from .train import SplitDecoder


def tune_search(decode: SplitDecoder, scorer: CiderD, limit: int | None = None,
                log: Callable[[str], None] = print) -> tuple[SearchSettings, list[dict]]:
    """Improve one setting at a time by validation CIDEr-D. The test split is never used."""
    tried: dict[SearchSettings, float] = {}

    def score(settings: SearchSettings) -> float:
        if settings not in tried:
            captions = decode("val", settings, limit)
            tried[settings] = scorer.mean((i, c["words"]) for i, c in captions.items())
            log(f"  {settings.label:<28} val CIDEr {tried[settings]:.4f}")
        return tried[settings]

    best = max([GREEDY, *(SearchSettings(beam=b) for b in (2, 3, 5, 7))], key=score)
    if best.beam > 1:
        best = max([best, *(replace(best, length_penalty=p) for p in (0.3, 0.6, 0.9, 1.2))], key=score)
        for rule in ("block_trigrams", "complete_endings"):
            best = max([best, replace(best, **{rule: True})], key=score)
    table = [{**s.to_dict(), "label": s.label, "val_cider": round(v, 4)} for s, v in tried.items()]
    return best, sorted(table, key=lambda r: -r["val_cider"])
