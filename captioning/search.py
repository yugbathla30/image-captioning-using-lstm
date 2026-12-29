"""Caption generation: greedy, sampling and beam search.

Every function returns word ids (rows, SEQ_LEN) padded with 0 after the end token, plus the
attention weights used for each word. All shapes are static, so TensorFlow can compile them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from keras import ops

from .backend import fold
from .dataset import SEQ_LEN
from .decoder import CaptionDecoder, sample
from .text import BOS, EOS, PAD, UNK, Vocabulary

NEVER = -1e9
# Words that cannot end a sentence. Used by the optional `complete_endings` rule.
DANGLING = "a an the of with in on at to and or for by from is are its his her their next near".split()


@dataclass(frozen=True)
class SearchSettings:
    beam: int = 5  # 1 = greedy
    length_penalty: float = 0.0  # 0 = plain sum of log-probabilities, higher favours longer captions
    block_trigrams: bool = False  # never repeat a three-word phrase, or a word twice in a row
    complete_endings: bool = False  # never stop right after "a", "with", ...

    @property
    def label(self) -> str:
        if self.beam == 1:
            return "greedy"
        parts = [f"beam{self.beam}"]
        parts += [f"lp{self.length_penalty:g}"] if self.length_penalty else []
        parts += ["norepeat"] if self.block_trigrams else []
        parts += ["endings"] if self.complete_endings else []
        return "_".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


GREEDY = SearchSettings(beam=1)
BEAM5 = SearchSettings(beam=5)


def _forbidden(vocab_size: int, first: bool) -> np.ndarray:
    """Penalty on ids that are not words. The very first word also cannot be the end token."""
    mask = np.zeros(vocab_size, np.float32)
    mask[[PAD, BOS, UNK] + ([EOS] if first else [])] = NEVER
    return mask


def mask_logits(logits, first: bool):
    return logits + ops.convert_to_tensor(_forbidden(logits.shape[-1], first))


def mask_sequence_logits(logits):
    """The same restriction for a whole caption (rows, SEQ_LEN, vocabulary)."""
    v = logits.shape[-1]
    return logits + ops.convert_to_tensor(np.stack([_forbidden(v, t == 0) for t in range(logits.shape[1])]))


def mask_flat_logits(logits, first_rows: int):
    """The same restriction for logits in the order of `flatten_steps`."""
    v, rest = logits.shape[-1], logits.shape[0] - first_rows
    return ops.concatenate([logits[:first_rows] + ops.convert_to_tensor(_forbidden(v, True)),
                            logits[first_rows:] + ops.convert_to_tensor(_forbidden(v, False))], 0) if rest else \
        logits + ops.convert_to_tensor(_forbidden(v, True))


def roll_out(model: CaptionDecoder, features, repeats: int = 1, seed=None):
    """Greedy decoding, or sampling from the model's distribution when a seed is given."""
    memory, state = model.start(features, repeats)
    rows = features.shape[0] * repeats
    word = ops.full((rows,), BOS, "int32")
    alive = ops.ones((rows,), "bool")
    words, alphas = [], []
    for t in range(SEQ_LEN):
        out, state, alpha = model.step(model.embed(word), state, memory)
        logits = mask_logits(model.to_logits(out), first=t == 0)
        word = ops.cast(ops.argmax(logits, -1), "int32") if seed is None else sample(logits, fold(seed, t))
        word = ops.where(alive, word, ops.zeros_like(word))  # PAD is 0
        alive = ops.logical_and(alive, word != EOS)
        words.append(word)
        alphas.append(alpha)
    return ops.stack(words, 1), ops.stack(alphas, 1)


def beam_search(model: CaptionDecoder, features, settings: SearchSettings, vocab: Vocabulary):
    """Beam search with static shapes. Returns the best caption of every image."""
    k, b, v = settings.beam, features.shape[0], model.vocab_size
    memory, state = model.start(features, k)
    dangling = np.zeros(v, np.float32)
    dangling[[vocab.index[w] for w in DANGLING if w in vocab.index]] = 1
    dangling = ops.convert_to_tensor(dangling)

    # All beams start identical, so only the first may be expanded in step one.
    scores = ops.convert_to_tensor(np.tile(np.array([[0.0] + [NEVER] * (k - 1)], np.float32), (b, 1)))
    lengths = ops.zeros((b, k), "float32")
    finished = ops.zeros((b, k), "bool")
    first_of_image = ops.arange(b, dtype="int32") * k
    only_pad = np.full((1, v), NEVER, np.float32)
    only_pad[0, PAD] = 0.0
    only_pad = ops.convert_to_tensor(only_pad)
    words, alphas = None, None

    for t in range(SEQ_LEN):
        last = words[:, -1] if t else ops.full((b * k,), BOS, "int32")
        out, state, alpha = model.step(model.embed(last), state, memory)
        logp = ops.log_softmax(mask_logits(model.to_logits(out), first=t == 0))
        if settings.block_trigrams and t:
            logp = _ban(logp, last, last > UNK)  # the same word twice in a row
            for j in range(t - 2):
                repeats = ops.logical_and(words[:, j] == words[:, t - 2], words[:, j + 1] == last)
                logp = _ban(logp, words[:, j + 2], repeats)
        if settings.complete_endings and t:
            logp = _ban(logp, ops.full((b * k,), EOS, "int32"), ops.take(dangling, last) > 0)
        # A finished beam stays as it is: its only continuation is padding at no cost.
        logp = ops.where(ops.reshape(finished, (b * k, 1)), only_pad, logp)

        # Compare candidates by their length-adjusted score, so finished and open beams compete fairly.
        totals = scores[..., None] + ops.reshape(logp, (b, k, v))
        new_lengths = lengths + ops.cast(ops.logical_not(finished), "float32")
        ranked = totals / _penalty(new_lengths, settings.length_penalty)[..., None]
        best = ops.cast(ops.top_k(ops.reshape(ranked, (b, k * v)), k)[1], "int32")
        parent, choice = ops.floor_divide(best, v), ops.mod(best, v)
        flat = ops.reshape(parent + first_of_image[:, None], (-1,))

        scores = ops.take_along_axis(ops.reshape(totals, (b, k * v)), best, axis=1)
        lengths = ops.take_along_axis(new_lengths, parent, axis=1)
        kept = ops.take(ops.reshape(finished, (-1,)), flat)
        finished = ops.logical_or(ops.reshape(kept, (b, k)), choice == EOS)
        choice, alpha = ops.reshape(choice, (-1, 1)), alpha[:, None, :]
        words = choice if words is None else ops.concatenate([ops.take(words, flat, axis=0), choice], 1)
        alphas = ops.take(alpha if alphas is None else ops.concatenate([alphas, alpha], 1), flat, axis=0)
        state = [ops.take(s, flat, axis=0) for s in state]

    # Prefer captions that ended; one cut off at the length limit is used only if none did.
    final = scores / _penalty(lengths, settings.length_penalty) + (1.0 - ops.cast(finished, "float32")) * (NEVER / 2)
    winner = ops.cast(ops.argmax(final, 1), "int32") + first_of_image
    return ops.take(words, winner, axis=0), ops.take(alphas, winner, axis=0)


def _penalty(lengths, alpha: float):
    return ((5.0 + lengths) / 6.0) ** alpha


def _ban(logp, ids, where):
    """Rule out one word per row wherever `where` is true."""
    return logp + ops.one_hot(ids, logp.shape[-1], dtype="float32") * (ops.cast(where, "float32") * NEVER)[:, None]


def generate(model: CaptionDecoder, features, settings: SearchSettings, vocab: Vocabulary):
    if settings.beam == 1:
        return roll_out(model, features)
    return beam_search(model, features, settings, vocab)
