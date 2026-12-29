"""CIDEr-D, matching the official COCO implementation, but fast enough to use during training.

Works on any hashable tokens: words for validation, word ids for the reinforcement reward.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Iterable, Sequence

Tokens = Sequence[Hashable]
N, SIGMA = 4, 6.0


def _ngrams(tokens: Tokens) -> Counter:
    tokens = tuple(tokens)
    return Counter(tokens[i:i + n] for n in range(1, N + 1) for i in range(len(tokens) - n + 1))


class CiderD:
    """Scores captions against fixed references. Word rarity is counted over those references.

    Reference vectors are built when first needed. Keeping them (`cache`) suits a validation set;
    for the full training set they would take several gigabytes.
    """

    def __init__(self, references: dict[int, list[Tokens]], cache: bool = True):
        frequency: Counter = Counter()
        for refs in references.values():
            frequency.update({g for r in refs for g in _ngrams(r)})
        self._log_images = math.log(max(len(references), 1))
        self._log_frequency = {g: math.log(n) for g, n in frequency.items()}
        self._tokens = references
        self._cache: dict | None = {} if cache else None

    def _vectors(self, image_id: int) -> list:
        if self._cache is not None and image_id in self._cache:
            return self._cache[image_id]
        vectors = [self._vector(_ngrams(r)) for r in self._tokens[image_id]]
        if self._cache is not None:
            self._cache[image_id] = vectors
        return vectors

    def _vector(self, counts: Counter):
        vector: dict = {}
        norms = [0.0] * N
        length = 0
        for gram, n in counts.items():
            weight = n * (self._log_images - self._log_frequency.get(gram, 0.0))
            vector[gram] = weight
            norms[len(gram) - 1] += weight * weight
            if len(gram) == 2:
                length += n
        return vector, [math.sqrt(x) for x in norms], length

    def score(self, image_id: int, tokens: Tokens) -> float:
        """CIDEr-D of one caption. 1.0 here is what papers print as 100."""
        return self.score_many(image_id, [tokens])[0]

    def score_many(self, image_id: int, captions: Sequence[Tokens]) -> list[float]:
        """Scores of several captions of the same image."""
        references = self._vectors(image_id)
        return [self._score(t, references) for t in captions]

    def _score(self, tokens: Tokens, references: list) -> float:
        hyp, hyp_norms, hyp_length = self._vector(_ngrams(tokens))
        total = 0.0
        for ref, ref_norms, ref_length in references:
            dots = [0.0] * N
            for gram, weight in hyp.items():
                other = ref.get(gram)
                if other is not None:
                    dots[len(gram) - 1] += min(weight, other) * other
            closeness = math.exp(-((hyp_length - ref_length) ** 2) / (2 * SIGMA**2))
            total += closeness * sum(d / (a * b) for d, a, b in zip(dots, hyp_norms, ref_norms) if a and b)
        return 10.0 * total / N / len(references)

    def mean(self, captions: Iterable[tuple[int, Tokens]]) -> float:
        scores = [self.score(i, t) for i, t in captions]
        return sum(scores) / len(scores)
