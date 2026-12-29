import json

import keras
import numpy as np
import pytest
import torch
from conftest import KINDS
from fastapi.testclient import TestClient

from captioning import search as training_search
from captioning.train import load_run
from captioning.torch_engine import TorchEngine
from server import inference
from server.inference import Decoder, Settings, Vocabulary, prepare, read_photo, search

SEARCHES = [Settings(beam=1), Settings(beam=5), Settings(beam=4, length_penalty=0.8, block_trigrams=True, complete_endings=True)]


@pytest.mark.parametrize("kind", KINDS, ids="-".join)
@pytest.mark.parametrize("settings", SEARCHES, ids=["greedy", "beam", "all rules"])
def test_app_and_training_code_write_the_same_captions(world, kind, settings):
    root, data = world
    _, model, _ = load_run(root / "runs" / "_".join(kind), data, TorchEngine())
    decoder, vocab = Decoder(root / "models" / "decoders" / "_".join(kind)), Vocabulary(root / "models" / "vocab.json")
    features = np.random.default_rng(5).normal(0, 1, (6, 16, 8)).astype(np.float32)
    with torch.no_grad():
        words, looks = training_search.generate(model, torch.from_numpy(features), training_search.SearchSettings(**vars(settings)), data.vocab)
    for i in range(6):
        mine, attention = search(decoder, features[i:i + 1], vocab, settings)
        assert mine == data.vocab.decode(keras.ops.convert_to_numpy(words[i]))
        np.testing.assert_allclose(attention, keras.ops.convert_to_numpy(looks[i])[: len(mine)], atol=2e-3)


@pytest.mark.parametrize("kind", [("single", "gru", "none"), ("single", "lstm", "luong"), ("two_layer", "lstm", "bahdanau")], ids="-".join)
def test_a_graph_with_a_fixed_number_of_beams_is_freed(world, kind, tmp_path, monkeypatch):
    """PyTorch 2.11 ignores the declaration that the number of beams is free. Every export is compared with the network."""
    import onnxruntime

    from captioning import export

    original = torch.onnx.export
    monkeypatch.setattr(torch.onnx, "export", lambda module, inputs, dynamic_shapes=None, **options: original(module, inputs, **options))
    root, data = world
    export.export_decoder(root / "runs" / "_".join(kind), data, tmp_path / "freed")
    step = onnxruntime.InferenceSession(str(tmp_path / "freed" / "step.onnx"), providers=["CPUExecutionProvider"])
    assert {i.shape[0] for i in step.get_inputs()} == {o.shape[0] for o in step.get_outputs()} == {"beams"}
    monkeypatch.setattr(export, "free_rows", lambda model, rows: None)
    with pytest.raises(Exception, match="invalid dimensions|is wrong for"):
        export.export_decoder(root / "runs" / "_".join(kind), data, tmp_path / "fixed")


@pytest.mark.parametrize("size", [224, 299, 384])
def test_photos_are_resized_as_in_training(size):
    import cv2

    from captioning.torch_engine import decode_image

    rng = np.random.default_rng(0)
    square = cv2.resize(rng.integers(0, 256, (40, 40, 3), np.uint8), (384, 384), interpolation=cv2.INTER_CUBIC)
    png = cv2.imencode(".png", square[..., ::-1])[1].tobytes()
    difference = prepare(square, size)[0].astype(int) - decode_image(png, size)
    assert np.abs(difference).max() <= 1 and (difference != 0).mean() < 0.001


def test_rotated_phone_photos_are_turned_upright():
    from io import BytesIO

    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was held upright
    file = BytesIO()
    Image.new("RGB", (80, 40), "red").save(file, "JPEG", exif=exif)
    assert read_photo(file.getvalue()).shape == (80, 40, 3)


@pytest.fixture(scope="module")
def client(world, photo, tmp_path_factory):
    from server import main

    samples = tmp_path_factory.mktemp("samples")
    (samples / "one.png").write_bytes(photo)
    (samples / "samples.json").write_text(json.dumps([{"id": "one", "file": "one.png"}]))
    main.MODELS, main.SAMPLES, main.PAGE = world[0] / "models", samples, samples
    with TestClient(main.app) as c:
        yield c


def ask(client, photo=None, **form):
    return client.post("/api/caption", data=form, files={"photo": ("photo.png", photo, "image/png")} if photo else None)


def test_setup_lists_every_model_with_its_measured_scores(client, world):
    setup = client.get("/api/setup").json()
    assert {m["id"] for m in setup["models"]} == {"_".join(k) for k in KINDS}
    for m in setup["models"]:
        measured = json.loads((world[0] / "runs" / m["id"] / "metrics" / "val_greedy.json").read_text())["scores"]
        assert m["scores"]["greedy"]["CIDEr"] == measured["CIDEr"]
    two = next(m for m in setup["models"] if m["layers"] == 2)
    tuned = json.loads((world[0] / "runs" / two["id"] / "metrics" / "val_tuned.json").read_text())["scores"]
    assert two["scores"]["beam"]["CIDEr"] == tuned["CIDEr"], "beam search means the tuned settings where they exist"
    assert setup["best"] == max(setup["models"], key=lambda m: m["scores"]["beam"]["CIDEr"])["id"]


def test_test_scores_are_shown_once_every_model_has_them(world, tmp_path):
    from server.models import ModelStore

    registry = json.loads((world[0] / "models" / "registry.json").read_text())
    (tmp_path / "vocab.json").write_bytes((world[0] / "models" / "vocab.json").read_bytes())
    for m in registry["models"][:-1]:
        m["scores"]["test"] = {k: {**v, "CIDEr": v["CIDEr"] + 1, "images": 7} for k, v in m["scores"]["val"].items()}
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    before = ModelStore(tmp_path).catalogue()
    assert before["scored_split"] == "val" and before["scored_photos"] == 20
    last = registry["models"][-1]
    last["scores"]["test"] = {k: {**v, "CIDEr": v["CIDEr"] - 1, "images": 7} for k, v in last["scores"]["val"].items()}
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    after = ModelStore(tmp_path).catalogue()
    assert after["scored_split"] == "test" and after["scored_photos"] == 7
    assert after["best"] == before["best"], "the best model is still chosen on validation"
    for a, b in zip(after["models"][:-1], before["models"][:-1]):
        assert a["scores"]["beam"]["CIDEr"] == pytest.approx(b["scores"]["beam"]["CIDEr"] + 1)


@pytest.mark.parametrize("kind", KINDS, ids="-".join)
def test_every_model_captions_an_upload(client, photo, kind):
    r = ask(client, photo, model="_".join(kind), mode="beam")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["words"] and body["width"] == 90 and body["height"] == 60 and body["milliseconds"]["total"] > 0
    if kind[2] == "none":
        assert body["attention"] is None
    else:
        assert np.array(body["attention"]).shape == (len(body["words"]), body["grid"] ** 2)
        np.testing.assert_allclose(np.sum(body["attention"], 1), 1, atol=2e-3)


def test_samples_and_uploads_of_the_same_photo_agree(client, photo):
    a, b = ask(client, photo, model="single_gru_luong").json(), ask(client, sample="one", model="single_gru_luong").json()
    assert a == b


@pytest.mark.parametrize("request_, code", [
    (dict(photo=b"not a photo", model="single_lstm_bahdanau"), 415),
    (dict(sample="one", model="unknown"), 404),
    (dict(sample="unknown", model="single_lstm_bahdanau"), 422),
    (dict(sample="one", model="single_lstm_bahdanau", mode="magic"), 422),
    (dict(photo=b"x" * (31 * 2**20), model="single_lstm_bahdanau"), 413),
])
def test_mistakes_get_a_clear_answer(client, request_, code):
    r = ask(client, **request_)
    assert r.status_code == code and r.json()["detail"]


def test_iphone_photos_are_captioned_and_shown(client):
    from io import BytesIO

    from PIL import Image

    file = BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (90, 2000, 3), np.uint8)).save(file, "HEIF")
    r = ask(client, file.getvalue(), model="single_lstm_luong")
    assert r.status_code == 200 and (r.json()["width"], r.json()["height"]) == (2000, 90)
    copy = client.post("/api/photo", files={"photo": ("a.heic", file.getvalue(), "image/heic")})
    assert copy.headers["content-type"] == "image/jpeg" and Image.open(BytesIO(copy.content)).size == (1600, 72)
    assert client.post("/api/photo", files={"photo": ("a.heic", b"nothing", "image/heic")}).status_code == 415


def test_files_outside_the_page_are_not_served(client):
    for path in ("/..%2f..%2frequirements.txt", "/%2e%2e/%2e%2e/etc/passwd", "/api/unknown"):
        r = client.get(path)
        assert r.status_code == 404 or "fastapi" not in r.text and "root:" not in r.text


def test_models_are_forgotten_when_memory_runs_out(world):
    from server.models import ModelStore

    store = ModelStore(world[0] / "models", budget_mb=3)
    for model in store.registry["models"]:
        model["megabytes"] = 1
    for info in store.registry["encoders"].values():
        info["megabytes"] = 0
    for kind in KINDS[:4]:
        store.decoder("_".join(kind))
    assert not store.is_loaded("_".join(KINDS[0])) and len(store._open) <= 2
