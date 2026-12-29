"""Tokenizer and vocabulary.

Captions are split the way the official COCO evaluator splits them (Stanford PTB rules, lower case,
punctuation removed), so the model learns the same words that it is scored on.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

_CLITICS = re.compile(r"(?<=[a-z0-9.])('s|'re|'ve|'ll|'d|'m)(?![a-z0-9])")
_NEGATION = re.compile(r"(?<=[a-z])(n't)(?![a-z0-9])")
_MERGED = {"cannot": "can not", "gonna": "gon na", "gotta": "got ta", "wanna": "wan na",
           "gimme": "gim me", "lemme": "lem me"}
_TOKEN = re.compile(
    r"""
    n't | '(?:s|re|ve|ll|d|m)\b            # clitics, already separated
    | (?:[a-z]\.){2,}                      # initialisms: u.s. a.m.
    | (?:mr|mrs|ms|dr|st|jr|sr|vs|mt|ave)\.  # abbreviations keep their full stop
    | \d+(?:[.,:/]\d+)+                    # 1,000  2.5  10:30  1/2
    | [^\W_]+(?:[-'][^\W_]+)*              # words, including t-shirt and o'clock
    | [&$%#@+=*]                           # symbols the evaluator keeps
    """,
    re.VERBOSE,
)


def tokenize(caption: str) -> list[str]:
    """Split one caption into lower-case words without punctuation."""
    text = caption.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = _NEGATION.sub(r" \1", text)
    text = _CLITICS.sub(r" \1", text)
    words = _TOKEN.findall(text)
    return [part for w in words for part in _MERGED.get(w, w).split(" ")]


class Vocabulary:
    """Word <-> id mapping. Ids 0-3 are reserved for padding, begin, end and unknown."""

    def __init__(self, words: list[str]):
        self.words = SPECIALS + words
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    @classmethod
    def build(cls, captions: Iterable[list[str]], min_count: int = 5) -> "Vocabulary":
        counts = Counter(w for c in captions for w in c)
        kept = sorted((w for w, n in counts.items() if n >= min_count), key=lambda w: (-counts[w], w))
        return cls(kept)

    def encode(self, words: list[str]) -> list[int]:
        return [self.index.get(w, UNK) for w in words]

    def decode(self, ids: Iterable[int]) -> list[str]:
        """Ids to words, stopping at the end token."""
        out = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                out.append(self.words[int(i)])
        return out

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.words[len(SPECIALS):], ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text()))
