"""A tiny set of untrained models of every kind, exported like the real ones. Their captions are nonsense, which is enough to
check that the app computes the same thing as the training code."""
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import cv2
import keras
import numpy as np
import pytest
import yaml

from captioning import checkpoint, encoders
from captioning.config import Config
from captioning.dataset import CaptionData, prepare_captions
from captioning.decoder import build_decoder
from captioning.export import export_app

KINDS = [("single", c, a) for c in ("lstm", "gru", "rnn") for a in ("bahdanau", "luong", "none")] + [("two_layer", "lstm", "bahdanau")]
WORDS = "a the man dog cat horse bird train boat pizza clock on in with of at grass beach street table red small runs sits".split()


def _tiny_cnn(include_top, weights, input_shape):
    image = keras.Input(input_shape)
    x = keras.layers.Conv2D(8, 8, strides=8, activation="relu", name="conv")(image / 255.0)
    return keras.Model(image, x)


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("app")
    rng = np.random.default_rng(0)
    images = [{"cocoid": i, "split": ["train", "val", "test"][i % 3],
               "sentences": [{"raw": " ".join(rng.choice(WORDS, 6))} for _ in range(5)]} for i in range(60)]
    (root / "karpathy.json").write_text(json.dumps({"images": images}))
    prepare_captions(root / "karpathy.json", root / "data", min_count=1, expected_sizes=None)
    data = CaptionData.load(root / "data")
    encoders.BACKBONES["resnet50"] = encoders.Backbone(_tiny_cnn, 32, 4, 8)  # stands in for the real, large one

    for decoder, cell, attention in KINDS:
        cfg = Config(name=f"{decoder}_{cell}_{attention}", decoder=decoder, cell=cell, attention=attention, units=24, embed_dim=12,
                     attention_dim=10, feature_dim=14, train_images=20, weight_decay=0.01)
        run = root / "runs" / cfg.name
        (run / "metrics").mkdir(parents=True)
        model = build_decoder(cfg, len(data.vocab), 16, 8)
        for v in model.variables:
            v.assign(rng.normal(0, 0.25, v.shape))  # small, because large random weights would amplify rounding
        checkpoint.save_weights(run / "best.npz", checkpoint.to_numpy(model.variables), {"epoch": 3, "split_hash": data.summary["split_hash"]})
        (run / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
        (run / "finished.json").write_text("{}")
        (run / "history.json").write_text(json.dumps([{"epoch": 1, "val_cider": 0.1, "hardware": "test"}]))
        for name, search in (("greedy", {"beam": 1}), ("beam5", {"beam": 5})) + ((("tuned", {"beam": 3, "length_penalty": 0.6, "block_trigrams": True,
                                                                                          "complete_endings": True}),) if decoder == "two_layer" else ()):
            settings = {"beam": 5, "length_penalty": 0.0, "block_trigrams": False, "complete_endings": False} | search
            scores = {k: round(float(rng.random()), 4) for k in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr")}
            (run / "metrics" / f"val_{name}.json").write_text(json.dumps({"search_name": name, "search": settings, "images": 20, "scores": scores}))
    export_app(root / "runs", data, root / "models", {"resnet50": None}, log=lambda s: None)
    return root, data


@pytest.fixture(scope="session")
def photo() -> bytes:
    rng = np.random.default_rng(1)
    image = cv2.resize(rng.integers(0, 256, (6, 9, 3), np.uint8), (90, 60), interpolation=cv2.INTER_CUBIC)
    return cv2.imencode(".png", image)[1].tobytes()
