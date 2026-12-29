"""Recurrent caption decoders.

Two designs share one interface, so training, search and heatmaps do not care which is used:

* `single`    one recurrent layer. The cell can be "lstm", "gru" or "rnn", the attention:
              "bahdanau"  additive scores from the previous state (Show, Attend and Tell)
              "luong"     multiplicative scores from the current state, with input feeding
              "none"      the average of all regions at every step, otherwise like "bahdanau"
* `two_layer` Up-Down: a first LSTM decides where to look, a second one writes the word.
"""
from __future__ import annotations

import keras
from keras import ops

from .backend import fold, uniform
from .config import Config


def dropout(x, rate: float, seed):
    """Dropout driven by an explicit seed, so a resumed run repeats the same masks. seed=None: off."""
    if seed is None or rate == 0.0:
        return x
    keep = uniform(ops.shape(x), seed) >= rate
    return ops.where(keep, x / (1.0 - rate), ops.zeros_like(x))


class BahdanauAttention(keras.layers.Layer):
    """Additive attention: score = v . tanh(W_q q + W_k k)."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.to_key = keras.layers.Dense(units, name="key")
        self.to_query = keras.layers.Dense(units, use_bias=False, name="query")
        self.to_score = keras.layers.Dense(1, use_bias=False, name="score")

    def keys(self, values):
        """The part that depends only on the image, computed once per caption."""
        return self.to_key(values)

    def call(self, query, keys, values):
        energy = self.to_score(ops.tanh(keys + self.to_query(query)[:, None, :]))[..., 0]
        # float32 softmax: bfloat16 is too coarse to spread weight over 144 regions.
        alpha = ops.softmax(ops.cast(energy, "float32"), axis=-1)
        context = ops.einsum("br,brd->bd", ops.cast(alpha, values.dtype), values)
        return context, alpha


class LuongAttention(keras.layers.Layer):
    """Multiplicative attention ("general"): score = q . W k, divided by the square root of the size if `scaled`."""

    def __init__(self, units: int, scaled: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.to_key = keras.layers.Dense(units, use_bias=False, name="key")  # units must equal the query size
        self.scale = units**-0.5 if scaled else 1.0

    def keys(self, values):
        return self.to_key(values) * self.scale

    def call(self, query, keys, values):
        energy = ops.einsum("bd,brd->br", query, keys)
        alpha = ops.softmax(ops.cast(energy, "float32"), axis=-1)
        context = ops.einsum("br,brd->bd", ops.cast(alpha, values.dtype), values)
        return context, alpha


class MeanPooling(keras.layers.Layer):
    """No attention: every region counts the same at every step."""

    def keys(self, values):
        return values[:, :, :0]  # nothing to precompute

    def call(self, query, keys, values):
        regions = values.shape[1]
        alpha = ops.full((ops.shape(values)[0], regions), 1.0 / regions, "float32")
        return ops.mean(values, axis=1), alpha


class Logits(keras.layers.Dense):
    """A dense layer whose results are float32, whatever it calculates in."""

    def call(self, inputs, training=None):
        return ops.cast(super().call(inputs, training), "float32")


CELLS = {"lstm": keras.layers.LSTMCell, "gru": keras.layers.GRUCell, "rnn": keras.layers.SimpleRNNCell}


class CaptionDecoder(keras.Model):
    """Maps image features and previous words to the next word's logits and attention weights."""

    def __init__(self, cfg: Config, vocab_size: int, **kwargs):
        super().__init__(**kwargs)
        if cfg.decoder not in ("single", "two_layer"):
            raise ValueError(f"Unknown decoder '{cfg.decoder}'")
        if cfg.cell not in CELLS or cfg.attention not in ("bahdanau", "luong", "none"):
            raise ValueError(f"Unknown cell '{cfg.cell}' or attention '{cfg.attention}'")
        if cfg.decoder == "two_layer" and (cfg.cell, cfg.attention) != ("lstm", "bahdanau"):
            raise ValueError("The two-layer decoder exists only with LSTM cells and Bahdanau attention")
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.embed = keras.layers.Embedding(vocab_size, cfg.embed_dim, name="embed")
        self.attend = {"bahdanau": lambda: BahdanauAttention(cfg.attention_dim, name="attend"),
                       "luong": lambda: LuongAttention(cfg.units, cfg.attention_scaling, name="attend"),
                       "none": lambda: MeanPooling(name="attend")}[cfg.attention]()
        self.word_cell = CELLS[cfg.cell](cfg.units, name="word_cell")
        # The largest matrix of the model. float16 is precise enough for it and far faster on a T4;
        # bfloat16 is not, so a TPU computes it in float32.
        logits_type = "mixed_float16" if keras.config.dtype_policy().name == "mixed_float16" else "float32"
        self.to_logits = Logits(vocab_size, dtype=logits_type, name="to_logits")
        if cfg.decoder == "single":
            self.init_h = keras.layers.Dense(cfg.units, activation="tanh", name="init_h")
            if cfg.cell == "lstm":
                self.init_c = keras.layers.Dense(cfg.units, activation="tanh", name="init_c")
            if cfg.attention == "luong":
                self.combine = keras.layers.Dense(cfg.units, activation="tanh", use_bias=False, name="combine")
            else:
                self.gate = keras.layers.Dense(1, activation="sigmoid", name="gate")
        else:
            self.norm = keras.layers.LayerNormalization(epsilon=1e-6, name="norm")
            self.project = keras.layers.Dense(cfg.feature_dim, activation="relu", name="project")
            self.look_cell = CELLS[cfg.cell](cfg.units, name="look_cell")

    # The three pieces used by both training and search ------------------------------------------

    def start(self, features, repeats: int = 1, seed=None):
        """Per-image work, done once. `repeats` copies it for several captions of the same image."""
        x = ops.cast(features, self.compute_dtype)
        if self.cfg.decoder == "single":
            pooled = ops.mean(x, axis=1)
            state = [self.init_h(pooled)] + ([self.init_c(pooled)] if self.cfg.cell == "lstm" else [])
            if self.cfg.attention == "luong":
                state.append(ops.zeros_like(state[0]))  # the previous step's output, fed back as input
            memory = [self.attend.keys(x), x]
        else:
            x = dropout(self.project(self.norm(x)), self.cfg.dropout, fold(seed, 1))
            pooled = ops.mean(x, axis=1)
            zeros = ops.zeros((ops.shape(x)[0], self.cfg.units), x.dtype)
            state = [zeros] * 4
            memory = [self.attend.keys(x), x, pooled]
        if repeats > 1:
            memory = [ops.repeat(m, repeats, axis=0) for m in memory]
            state = [ops.repeat(s, repeats, axis=0) for s in state]
        return memory, state

    def step(self, word, state, memory):
        """One word. `word` is the embedded previous word. Returns output, new state, attention."""
        if self.cfg.decoder == "single":
            keys, values = memory
            if self.cfg.attention == "luong":
                *state, fed = state
                hidden, state = self.word_cell(ops.concatenate([word, fed], -1), state)
                context, alpha = self.attend(hidden, keys, values)
                out = self.combine(ops.concatenate([context, hidden], -1))
                return out, [*state, out], alpha
            context, alpha = self.attend(state[0], keys, values)
            context = context * self.gate(state[0])
            out, state = self.word_cell(ops.concatenate([word, context], -1), state)
            return out, list(state), alpha
        keys, values, pooled = memory
        h1, c1, h2, c2 = state
        look, (h1, c1) = self.look_cell(ops.concatenate([h2, pooled, word], -1), [h1, c1])
        context, alpha = self.attend(look, keys, values)
        out, (h2, c2) = self.word_cell(ops.concatenate([context, look], -1), [h2, c2])
        return out, [h1, c1, h2, c2], alpha

    def call(self, features, words, seed=None, feed_back=0.0, scheduled: bool = False, owner=None, running=None):
        """Teacher forcing over `words` (captions, length); features may hold fewer rows (images).

        With `scheduled`, each input word is replaced by a word sampled from the model's own
        previous prediction with probability `feed_back`.

        `owner` and `running` skip the work for padding, which is almost half of all steps. The
        captions must then be sorted, longest first. `owner` names the image of each caption, and only
        the first `running[t]` captions take part in step t. The results are then lists with one
        entry per step, see `flatten_steps`.
        """
        skip = running is not None
        if skip:
            memory, state = self.start(features, 1, seed)
            memory, state = [ops.take(m, owner, axis=0) for m in memory], [ops.take(s, owner, axis=0) for s in state]
        else:
            running = [words.shape[0]] * words.shape[1]
            memory, state = self.start(features, words.shape[0] // features.shape[0] if words.shape[0] else 1, seed)
        rate, rows = self.cfg.dropout, words.shape[0]
        embedded = None if scheduled else dropout(self.embed(words), rate, fold(seed, 2))
        outputs, alphas, logits = [], [], []
        for t, n in enumerate(running):
            if skip and n < rows:
                rows, memory, state = n, [m[:n] for m in memory], [s[:n] for s in state]
            if scheduled:
                current = words[:n, t] if skip else words[:, t]
                if t > 0:
                    draw = fold(seed, 100 + 2 * t)
                    own = sample(ops.stop_gradient(logits[-1][:n] if skip else logits[-1]), draw)
                    current = ops.where(uniform(ops.shape(own), fold(draw, 1)) < ops.cast(feed_back, "float32"), own, current)
                word = dropout(self.embed(current), rate, fold(seed, 200 + t))
            else:
                word = embedded[:n, t] if skip else embedded[:, t]
            out, state, alpha = self.step(word, state, memory)
            alphas.append(alpha)
            if scheduled:
                logits.append(self.to_logits(dropout(out, rate, fold(seed, 300 + t))))
            else:
                outputs.append(out)
        if skip:
            return (ops.concatenate(logits, 0) if scheduled
                    else self.to_logits(dropout(ops.concatenate(outputs, 0), rate, fold(seed, 3)))), alphas
        if scheduled:
            return ops.stack(logits, 1), ops.stack(alphas, 1)
        return self.to_logits(dropout(ops.stack(outputs, 1), rate, fold(seed, 3))), ops.stack(alphas, 1)


def flatten_steps(values, running):
    """(captions, length) -> the same order as the logits of a call with `running`: step after step."""
    return ops.concatenate([values[:n, t] for t, n in enumerate(running)], 0)


def sample(logits, seed):
    """Draw from softmax(logits) with the Gumbel trick, which compiles on every device."""
    noise = uniform(ops.shape(logits), seed, 1e-7, 1.0)
    return ops.cast(ops.argmax(logits - ops.log(-ops.log(noise)), -1), "int32")


def build_decoder(cfg: Config, vocab_size: int, regions: int, dim: int, policy: str = "float32") -> CaptionDecoder:
    """Create the decoder and all of its variables."""
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy(policy)
    try:
        # A fixed seed per run: the starting weights are part of the experiment.
        keras.utils.set_random_seed(cfg.seed)
        model = CaptionDecoder(cfg, vocab_size, name="decoder")
        # Symbolic inputs create the variables without running anything op by op on a TPU.
        model(keras.Input(batch_shape=(1, regions, dim)), keras.Input(batch_shape=(1, 2), dtype="int32"))
    finally:
        keras.config.set_dtype_policy(previous)
    return model
