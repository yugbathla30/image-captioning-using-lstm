import functools
import gc

import keras
import numpy as np
import pytest

from captioning import backend, checkpoint
from captioning.config import Config
from captioning.train import Reward, Trainer, load_run

on_tensorflow = pytest.mark.skipif(backend.NAME != "tensorflow", reason="needs several devices")
on_torch = pytest.mark.skipif(backend.NAME != "torch", reason="PyTorch engine only")


@pytest.fixture(autouse=True)
def free_memory():
    yield
    keras.backend.clear_session()
    gc.collect()


SMALL = dict(encoder="toy", train_images=None, batch_images=8, units=48, embed_dim=24, attention_dim=16,
             feature_dim=24, epochs=3, patience=99, learning_rate=5e-3, dropout=0.0)


def cpu():
    if backend.NAME == "torch":
        return backend.detect_engine()
    import tensorflow as tf
    from captioning.tf_engine import TFEngine

    return TFEngine(tf.distribute.get_strategy(), "cpu")


@functools.cache
def two_cpus():
    """One shared strategy: TensorFlow numbers cross-device sums per strategy but remembers their
    shapes per process, so a second strategy with another model would clash. Real runs have one."""
    import tensorflow as tf
    from captioning.tf_engine import TFEngine

    return TFEngine(tf.distribute.MirroredStrategy(["CPU:0", "CPU:1"]), "cpu")


def fit(world, runs, engine=None, minutes=None, **settings):
    data, root = world
    cfg = Config(**{"name": "run", **SMALL, **settings})
    t = Trainer(cfg, data, root / "features", runs, engine or cpu(), log=lambda s: None)
    return t, t.fit(minutes)


def weights(t):
    return checkpoint.to_numpy(t.model.trainable_variables)


MODELS = [dict(decoder="two_layer")] + [dict(cell=c, attention=a) for c in ("lstm", "gru", "rnn") for a in ("bahdanau", "luong", "none")]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: "-".join(m.values()))
def test_learns_the_toy_world(world, tmp_path, model):
    t, status = fit(world, tmp_path, **model, epochs=40)
    assert status == "finished"
    captions = t.decode("val")
    data = world[0]
    right = 0
    for coco_id, c in captions.items():
        i = coco_id - 1000
        right += "dog cat horse bird train boat pizza clock".split()[i % 8] in c["words"]
    assert right / len(captions) > 0.9, "the captions ignore the image"
    assert t.best > 2.0


@on_tensorflow
@pytest.mark.parametrize("extra", [
    dict(),
    dict(decoder="two_layer", schedule="warmup_cosine", weight_decay=0.01, label_smoothing=0.1, ema=0.9, clip_norm=0.3),
])
def test_two_replicas_equal_one(world, tmp_path, extra):
    """Same batches on one or two devices must give the same model, including clipping."""
    one, _ = fit(world, tmp_path / "a", epochs=2, **extra)
    two, _ = fit(world, tmp_path / "b", two_cpus(), epochs=2, **extra)
    for a, b in zip(weights(one), weights(two)):
        np.testing.assert_allclose(a, b, atol=2e-3)
    assert one.history[-1]["loss"] == pytest.approx(two.history[-1]["loss"], rel=1e-3)


@pytest.mark.parametrize("extra", [
    dict(dropout=0.3, ema=0.9, schedule="warmup_cosine"),
    dict(dropout=0.3, scheduled_sampling=0.3, scheduled_sampling_epochs=2, decoder="two_layer"),
])
def test_resumed_run_equals_uninterrupted_run(world, tmp_path, extra):
    straight, _ = fit(world, tmp_path / "a", epochs=4, **extra)
    paused, status = fit(world, tmp_path / "b", minutes=1e-6, epochs=4, **extra)
    assert status == "paused" and paused.epoch == 1
    for _ in range(3):
        resumed, status = fit(world, tmp_path / "b", minutes=1e-6, epochs=4, **extra)
    assert resumed.epoch == 4
    for a, b in zip(weights(straight), weights(resumed)):
        np.testing.assert_allclose(a, b, atol=1e-5)
    assert [h["val_cider"] for h in straight.history] == pytest.approx([h["val_cider"] for h in resumed.history], abs=1e-6)


def test_changed_settings_cannot_reuse_a_run(world, tmp_path):
    fit(world, tmp_path, epochs=1)
    with pytest.raises(ValueError, match="learning_rate"):
        fit(world, tmp_path, epochs=2, learning_rate=1e-3)


def test_best_weights_reload_to_the_same_score(world, tmp_path):
    t, _ = fit(world, tmp_path, epochs=5, ema=0.8)
    data, root = world
    cfg, model, meta = load_run(tmp_path / "run", data, cpu())
    t.model.set_weights(model.get_weights())
    assert t.validate() == pytest.approx(meta["val_cider_greedy"], abs=1e-6)
    assert meta["val_cider_greedy"] == pytest.approx(t.best)


def test_reward_is_relative_to_the_other_samples(world):
    data, _ = world
    reward = Reward(data, None, 2)
    good = data.table[0, 0, 1:]
    bad = np.zeros_like(good)
    bad[:2] = [data.vocab.index["a"], 2]
    advantage, mean = reward(np.array([0]), np.stack([good, bad]))
    assert advantage[0] > 0 > advantage[1] and advantage.sum() == pytest.approx(0, abs=1e-5) and mean > 0


@pytest.mark.parametrize("engine", [cpu, pytest.param(two_cpus, marks=on_tensorflow)])
def test_scst_raises_the_score_of_a_half_trained_model(world, tmp_path, engine):
    start, _ = fit(world, tmp_path, name="ce", epochs=4, learning_rate=2e-3)
    after, _ = fit(world, tmp_path, engine(), name="rl", epochs=8, learning_rate=2e-3, scst=True, init_from="ce", clip_norm=1.0)
    assert after.history[0] == {"epoch": 0, "val_cider": pytest.approx(start.best)}
    rewards = [h["reward"] for h in after.history[1:]]
    assert rewards[-1] > rewards[0] and after.best > start.best


def test_fine_tuning_that_only_hurts_keeps_the_starting_weights(world, tmp_path):
    start, _ = fit(world, tmp_path, name="ce", epochs=10)
    broken, _ = fit(world, tmp_path, name="rl", epochs=1, scst=True, init_from="ce", learning_rate=1.0)
    _, model, meta = load_run(tmp_path / "rl", world[0], cpu())
    assert meta["epoch"] == 0 and meta["val_cider_greedy"] == pytest.approx(start.best)


def test_interrupted_save_is_recovered(tmp_path):
    path = tmp_path / "last.npz"
    checkpoint.save_weights(path, [np.ones(3)], {"epoch": 1})
    path.rename(path.with_suffix(".partial"))  # the session ended after writing the new file ...
    path.write_bytes(b"")  # ... and emptying the old one
    assert checkpoint.recover(path)
    with np.load(path) as z:
        assert (z["w0"] == 1).all()
    path.with_suffix(".partial").write_bytes(b"half a file")  # it ended while still writing
    assert checkpoint.recover(path) and path.stat().st_size > 0


def test_spaced_out_saves_resume_from_a_consistent_epoch(world, tmp_path):
    data, root = world
    cfg = Config(**{"name": "run", **SMALL, "epochs": 6})
    t = Trainer(cfg, data, root / "features", tmp_path, cpu(), log=lambda s: None, save_minutes=60)
    t.fit(1e-6)  # one epoch, then a clean pause, which saves
    t.fit = None
    crashed = Trainer(cfg, data, root / "features", tmp_path, cpu(), log=lambda s: None, save_minutes=60)
    crashed._save = lambda: (_ for _ in ()).throw(KeyboardInterrupt())  # dies before its next save
    with pytest.raises(KeyboardInterrupt):
        crashed.fit()
    again = Trainer(cfg, data, root / "features", tmp_path, cpu(), log=lambda s: None)
    again._start()
    _, _, meta = load_run(tmp_path / "run", data, cpu())
    assert again.epoch == 1 and meta["epoch"] == 1 and meta["val_cider_greedy"] == pytest.approx(again.best)


@functools.cache
def _tpu_like():
    from captioning.tf_engine import TFEngine

    return TFEngine(two_cpus().strategy, "tpu")


@on_tensorflow
def test_everything_works_in_bfloat16_like_a_tpu(world, tmp_path):
    """The TPU's number formats and two devices, on CPU: training, SCST, beam search and resuming."""
    from captioning.search import SearchSettings

    data, root = world
    extra = dict(decoder="two_layer", dropout=0.1, label_smoothing=0.1, ema=0.9, weight_decay=0.01, learning_rate=1e-2)
    ce, _ = fit(world, tmp_path, _tpu_like(), name="ce", epochs=25, **extra)
    assert ce.model.compute_dtype == "bfloat16" and all(v.dtype == "float32" for v in ce.model.trainable_variables)
    assert ce.best > 2.0
    rl, _ = fit(world, tmp_path, _tpu_like(), name="rl", epochs=2, scst=True, init_from="ce", decoder="two_layer")
    assert rl.best >= ce.best - 1e-6
    full = SearchSettings(beam=3, length_penalty=0.6, block_trigrams=True, complete_endings=True)
    captions = rl.decode("val", full, with_attention=True)
    assert len(captions) == 16
    for c in captions.values():
        np.testing.assert_allclose(c["alpha"].sum(-1), 1.0, atol=1e-2)


@on_tensorflow
@pytest.mark.parametrize("model", [dict(decoder="two_layer"), dict(cell="gru", attention="luong")], ids=["two_layer", "gru-luong"])
def test_everything_works_in_float16_like_a_t4(world, tmp_path, model):
    """The GPU's number format, on CPU: loss scaling, training, SCST and scoring in full precision."""
    import tensorflow as tf
    from captioning.search import SearchSettings
    from captioning.tf_engine import TFEngine

    data, root = world
    t4 = TFEngine(tf.distribute.get_strategy(), "gpu")
    extra = dict(dropout=0.1, label_smoothing=0.1, ema=0.9, weight_decay=0.01, learning_rate=1e-2, **model)
    ce, _ = fit(world, tmp_path, t4, name="ce", epochs=25, **extra)
    assert ce.model.compute_dtype == "float16" and all(v.dtype == "float32" for v in ce.model.trainable_variables)
    assert ce.best > 2.0
    rl, _ = fit(world, tmp_path, t4, name="rl", epochs=2, scst=True, init_from="ce", **model)
    assert rl.best >= ce.best - 1e-6
    cfg, scored, meta = load_run(tmp_path / "rl", data, t4)
    assert scored.compute_dtype == "float32"
    rl.model.set_weights(scored.get_weights())
    assert rl.validate() == pytest.approx(meta["val_cider_greedy"], abs=0.02)
    assert len(rl.decode("val", SearchSettings(beam=3))) == 16


@on_tensorflow
@pytest.mark.parametrize("kind", ["gpu", "tpu"])
def test_scheduled_sampling_in_half_precision(world, tmp_path, kind):
    """Keras turns the probability of feeding words back into the decoder's number format as well."""
    import tensorflow as tf
    from captioning.tf_engine import TFEngine

    engine = _tpu_like() if kind == "tpu" else TFEngine(tf.distribute.get_strategy(), "gpu")
    t, state = fit(world, tmp_path, engine, decoder="two_layer", epochs=20, scheduled_sampling=0.25, scheduled_sampling_epochs=5,
                   dropout=0.1, label_smoothing=0.1, ema=0.9, weight_decay=0.01, learning_rate=1e-2)
    assert t.model.compute_dtype in ("float16", "bfloat16") and state == "finished" and t.best > 2.0


@on_tensorflow
def test_loss_scale_recovers_from_an_overflow(world, tmp_path):
    """A step whose gradients overflow must change nothing except the scale."""
    import tensorflow as tf
    from captioning.tf_engine import TFEngine

    t = Trainer(Config(name="run", **{**SMALL, "epochs": 1}), world[0], world[1] / "features", tmp_path,
                TFEngine(tf.distribute.get_strategy(), "gpu"), log=lambda s: None)
    steps, before = t._engine_steps, weights(t)
    steps.scale.value.assign(1e30)
    features, words, owner, _need, _rows = next(steps._batches(0))
    steps._supervised((words.shape[0],) * (words.shape[1] - 1))(features, words, owner, tf.constant(0.0))
    assert int(steps.scale.skipped) == 1 and float(steps.scale.value) == pytest.approx(5e29)
    assert int(t.optimizer.iterations) == 0
    for a, b in zip(before, weights(t)):
        np.testing.assert_array_equal(a, b)
    steps.scale.value.assign(2.0**10)
    step = steps._supervised((words.shape[0],) * (words.shape[1] - 1))
    step(features, words, owner, tf.constant(0.0))
    assert int(t.optimizer.iterations) == 1
    # TensorFlow keeps int32 variables on the CPU. A compiled step on a real GPU cannot reach them there.
    used = step.get_concrete_function(features, words, owner, tf.constant(0.0)).variables
    assert len(used) > 10 and all(v.dtype != tf.int32 for v in used)


@on_torch
@pytest.mark.parametrize("extra", [
    dict(),
    dict(decoder="two_layer", schedule="warmup_cosine", weight_decay=0.01, label_smoothing=0.1, clip_norm=0.3),
])
def test_batch_in_parts_equals_whole_batch(world, tmp_path, extra):
    """Splitting a batch to save memory must not change the result."""
    whole, _ = fit(world, tmp_path / "a", epochs=2, **extra)
    parts = cpu()
    parts.part_images = 3
    split, _ = fit(world, tmp_path / "b", parts, epochs=2, **extra)
    for a, b in zip(weights(whole), weights(split)):
        np.testing.assert_allclose(a, b, atol=2e-3)
    assert whole.history[-1]["loss"] == pytest.approx(split.history[-1]["loss"], rel=1e-3)
