import itertools

import numpy as np
import pytest
from keras import ops

from captioning import search
from captioning.config import Config
from captioning.decoder import build_decoder, flatten_steps
from captioning.losses import caption_loss, caption_loss_without_padding
from captioning.search import SearchSettings, beam_search, mask_logits, roll_out
from captioning.text import EOS, PAD, UNK, Vocabulary

WORDS = Vocabulary(["a", "dog", "runs"])  # ids 4, 5, 6


SINGLE = [("single", cell, attention) for cell in ("lstm", "gru", "rnn") for attention in ("bahdanau", "luong", "none")]


@pytest.fixture(params=[*SINGLE, ("two_layer", "lstm", "bahdanau")], ids="-".join)
def model(request):
    decoder, cell, attention = request.param
    cfg = Config(name="m", decoder=decoder, cell=cell, attention=attention, units=12, embed_dim=8, attention_dim=8, feature_dim=8)
    m = build_decoder(cfg, len(WORDS), 4, 6)
    rng = np.random.default_rng(3)
    for v in m.variables:  # spread-out weights give clearly different captions
        v.assign(rng.normal(0, 0.9, v.shape))
    return m


FEATURES = ops.convert_to_tensor(np.random.default_rng(0).normal(size=(3, 4, 6)), "float32")


def ids(values):
    return ops.convert_to_tensor(values, "int32")


def array(x):
    return ops.convert_to_numpy(x)


def _score(m, feature, words, alpha):
    """Log-probability of a full caption, computed word by word."""
    memory, state = m.start(feature[None])
    total, last = 0.0, 1
    for t, i in enumerate(words):
        out, state, _ = m.step(m.embed(ids([last])), state, memory)
        total += float(ops.log_softmax(mask_logits(m.to_logits(out), t == 0))[0, i])
        last = i
    return total / ((5 + len(words)) / 6) ** alpha


@pytest.mark.parametrize("alpha", [0.0, 0.8])
def test_beam_search_finds_the_true_best_caption(model, monkeypatch, alpha):
    """With a beam as wide as the search space, the result must equal brute force."""
    monkeypatch.setattr(search, "SEQ_LEN", 4)
    options = [list(p) + [EOS] for n in (1, 2, 3) for p in itertools.product((4, 5, 6), repeat=n)]
    words, _ = beam_search(model, FEATURES, SearchSettings(beam=40, length_penalty=alpha), WORDS)
    for feature, found in zip(FEATURES, array(words)):
        best = max(options, key=lambda ids: _score(model, feature, ids, alpha))
        assert [i for i in found if i != PAD] == best


def test_beam_of_one_equals_greedy(model):
    greedy, a = roll_out(model, FEATURES)
    beam, b = beam_search(model, FEATURES, SearchSettings(beam=1), WORDS)
    for g, w, x, y in zip(array(greedy), array(beam), array(a), array(b)):
        assert (g == w).all()
        n = (g != PAD).sum()
        np.testing.assert_allclose(x[:n], y[:n], atol=1e-5)


def test_beam_attention_belongs_to_the_winning_words(model):
    words, alphas = beam_search(model, FEATURES, SearchSettings(beam=5), WORDS)
    for i, (found, alpha) in enumerate(zip(array(words), array(alphas))):
        memory, state = model.start(FEATURES[i:i + 1])
        last = 1
        for t in range((found != PAD).sum()):
            _, state, expected = model.step(model.embed(ids([last])), state, memory)
            np.testing.assert_allclose(alpha[t], array(expected[0]), atol=1e-5)
            last = int(found[t])


def test_search_rules(model):
    # Make the model love repeating itself and stopping after "a".
    bias = model.to_logits.bias
    bias.assign([0, 0, 3.0, 9.0, 6.0, 2.0, 2.0])
    free = array(beam_search(model, FEATURES, SearchSettings(beam=4), WORDS)[0])
    ruled = array(beam_search(model, FEATURES, SearchSettings(beam=4, block_trigrams=True, complete_endings=True), WORDS)[0])
    assert UNK not in free and UNK not in ruled
    for found in ruled:
        text = [i for i in found if i not in (PAD, EOS)]
        assert all(x != y for x, y in zip(text, text[1:]))
        trigrams = list(zip(text, text[1:], text[2:]))
        assert len(trigrams) == len(set(trigrams))
        if EOS in found:
            assert text[-1] != 4


def test_step_by_step_equals_teacher_forcing(model):
    words = ids([[1, 4, 5, 6], [1, 6, 5, 4], [1, 5, 5, 4]])
    logits, alphas = model(FEATURES, words)
    memory, state = model.start(FEATURES)
    for t in range(4):
        out, state, alpha = model.step(model.embed(words[:, t]), state, memory)
        np.testing.assert_allclose(array(model.to_logits(out)), array(logits[:, t]), atol=1e-5)
        np.testing.assert_allclose(array(alpha), array(alphas[:, t]), atol=1e-5)
    np.testing.assert_allclose(array(ops.sum(alphas, -1)), 1.0, atol=1e-5)


def test_grouped_captions_equal_repeated_images(model):
    words = ids(np.random.default_rng(1).integers(4, 7, (6, 5)))
    grouped, _ = model(FEATURES, words)
    plain, _ = model(ops.repeat(FEATURES, 2, 0), words)
    np.testing.assert_allclose(array(grouped), array(plain), atol=1e-5)


def test_skipping_padding_changes_nothing(model):
    """The compact calculation must give the logits and the loss of the full one."""
    rng = np.random.default_rng(2)
    full = np.zeros((6, 6), np.int64)  # 3 images with 2 captions each
    for row, n in zip(full, (5, 2, 4, 1, 3, 5)):
        row[0], row[1:n], row[n] = 1, rng.integers(4, 7, n - 1), EOS
    logits, alphas = model(FEATURES, ids(full[:, :-1]))
    targets = full[:, 1:]
    lengths = (targets != PAD).sum(1)
    order = np.argsort(-lengths, kind="stable")
    exact = [int((lengths > t).sum()) for t in range(5)]
    for running in (exact, [min(6, n + 2) for n in exact], [6] * 5):
        short, parts = model(FEATURES, ids(full[order, :-1]), owner=ids(order // 2), running=running)
        expected = flatten_steps(array(logits)[order], running)
        keep = array(flatten_steps(ids(targets[order]), running)) != PAD
        np.testing.assert_allclose(array(short)[keep], array(expected)[keep], atol=1e-5)
        a = caption_loss(logits, alphas, ids(targets), 0.1, 1.0, 17.0)
        b = caption_loss_without_padding(short, parts, ids(targets[order]), running, 0.1, 1.0, 17.0)
        assert float(a) == pytest.approx(float(b), rel=1e-5)


def test_sampling_follows_the_model_distribution(model):
    features = FEATURES[:1]
    first = roll_out(model, features, repeats=6000, seed=(5, 7))[0]
    memory, state = model.start(features)
    out, _, _ = model.step(model.embed(ids([1])), state, memory)
    p = array(ops.softmax(mask_logits(model.to_logits(out), True))[0])
    np.testing.assert_allclose(np.bincount(array(first)[:, 0], minlength=7) / 6000, p, atol=0.025)


def test_attention_types_look_where_they_should():
    """"none" must spread evenly and ignore where things are; the others must depend on the regions."""
    moved = ops.flip(FEATURES, 1)
    words = ids([[1, 4, 5, 6]] * 3)
    for cell, attention in itertools.product(("lstm", "gru", "rnn"), ("bahdanau", "luong", "none")):
        m = build_decoder(Config(name="m", cell=cell, attention=attention, units=12, embed_dim=8, attention_dim=8), len(WORDS), 4, 6)
        (a, alpha), (b, beta) = m(FEATURES, words), m(moved, words)
        # Shuffling the regions shuffles the attention and changes nothing else.
        np.testing.assert_allclose(array(a), array(b), atol=1e-5)
        np.testing.assert_allclose(array(alpha)[..., ::-1], array(beta), atol=1e-5)
        spread = np.ptp(array(alpha), axis=-1).max()
        assert (spread < 1e-6) if attention == "none" else (spread > 1e-3)


def test_scaled_luong_attention():
    """Scaling divides the scores by the square root of the size, which spreads the attention."""
    from captioning.decoder import LuongAttention

    rng = np.random.default_rng(0)
    values, query = rng.normal(size=(2, 9, 6)).astype("float32"), rng.normal(size=(2, 16)).astype("float32")
    plain, scaled = LuongAttention(16), LuongAttention(16, True)
    alphas = []
    for attend in (plain, scaled):
        attend.keys(values)
        attend.to_key.set_weights([np.full((6, 16), 0.5, "float32") * np.linspace(-1, 1, 16, dtype="float32")])
        alphas.append(ops.convert_to_numpy(attend(ops.convert_to_tensor(query), attend.keys(values), ops.convert_to_tensor(values))[1]))
    expected = alphas[0] ** (1 / 4)
    np.testing.assert_allclose(alphas[1], expected / expected.sum(1, keepdims=True), rtol=1e-4)
    assert alphas[1].max() < alphas[0].max()


@pytest.mark.parametrize("settings", [dict(cell="transformer"), dict(attention="dot"), dict(decoder="two_layer", cell="gru")])
def test_unknown_model_types_are_refused(settings):
    with pytest.raises(ValueError):
        build_decoder(Config(name="m", **settings), len(WORDS), 4, 6)
