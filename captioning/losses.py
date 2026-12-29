"""Training losses, written once for every backend."""
from __future__ import annotations

from keras import ops

from .decoder import flatten_steps
from .text import PAD


def _word_logp(logp, words):
    return ops.take_along_axis(logp, words[..., None], axis=-1)[..., 0]


def caption_loss(logits, alphas, targets, smoothing: float, attention_reg: float, token_share, image_share: float = 1.0):
    """Label-smoothed cross-entropy per word, plus the doubly stochastic attention penalty.

    `token_share` is the number of real words that this sum is divided by. Taking it from the whole
    batch makes the result independent of how many devices or parts share the work. `image_share`
    does the same for the attention penalty: the fraction of the batch that is processed here.
    """
    mask = ops.cast(targets != PAD, "float32")
    logp = ops.log_softmax(logits)
    loss = -_word_logp(logp, targets)
    if smoothing:
        loss = (1.0 - smoothing) * loss - smoothing * ops.mean(logp, -1)
    total = ops.sum(loss * mask) / token_share
    if attention_reg:
        # Over a whole caption, every image region should receive about one unit of attention.
        seen = ops.sum(alphas * mask[..., None], 1)
        total = total + image_share * attention_reg * ops.mean((1.0 - seen) ** 2)
    return total


def caption_loss_without_padding(logits, alphas, targets, running, smoothing: float, attention_reg: float,
                                 token_share, image_share: float = 1.0):
    """`caption_loss` for a model call with `running`. Same value, computed without the padded words."""
    words = flatten_steps(targets, running)
    mask = ops.cast(words != PAD, "float32")
    logp = ops.log_softmax(logits)
    loss = -_word_logp(logp, words)
    if smoothing:
        loss = (1.0 - smoothing) * loss - smoothing * ops.mean(logp, -1)
    total = ops.sum(loss * mask) / token_share
    if attention_reg:
        rows = targets.shape[0]
        seen = 0.0
        for t, (n, alpha) in enumerate(zip(running, alphas)):
            alpha = alpha * ops.cast(targets[:n, t] != PAD, "float32")[:, None]
            seen = seen + (ops.pad(alpha, [[0, rows - n], [0, 0]]) if n < rows else alpha)
        total = total + image_share * attention_reg * ops.mean((1.0 - seen) ** 2)
    return total


def policy_loss(logits, sampled, advantage, token_share):
    """REINFORCE: raise the probability of captions that beat their siblings.

    `sampled` holds captions, or single words in the order of `flatten_steps`. `advantage` has one value per row.
    """
    mask = ops.cast(sampled != PAD, "float32")
    advantage = advantage if len(sampled.shape) == 1 else advantage[:, None]
    return -ops.sum(_word_logp(ops.log_softmax(logits), sampled) * mask * advantage) / token_share
