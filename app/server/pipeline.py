"""One photo and one model in, one caption with its attention out. The app and the terminal both use it."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from .inference import Stopwatch, join_words, prepare, read_photo, search
from .models import ModelStore


class Recent(OrderedDict):
    """A small memory of recent results."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def remember(self, key, value) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


class Pipeline:
    def __init__(self, store: ModelStore):
        self.store = store
        self._features = Recent(32)

    def __call__(self, photo_bytes: bytes, model_id: str, mode: str) -> dict:
        info = self.store.model(model_id)
        name, spec = info["encoder"], self.store.registry["encoders"][info["encoder"]]
        # Loading a model is not part of its speed, so it happens before the clock starts.
        encoder, decoder = self.store.encoder(name), self.store.decoder(model_id)
        watch = Stopwatch()
        photo = read_photo(photo_bytes)
        height, width = photo.shape[:2]
        key = (hashlib.sha256(photo_bytes).hexdigest(), name)
        known = self._features.get(key)
        if known is None:
            pixels = prepare(photo, spec["input_size"])
            watch.lap("photo")
            features = encoder.run(None, {"photo": pixels})[0]
            watch.lap("encoder")
            self._features.remember(key, (features, {k: watch.times[k] for k in ("photo", "encoder")}))
        else:
            # The time of the encoder still counts: the model needs it for every new photo.
            features, watch.times = known[0], dict(known[1])
        watch.lap("_")
        settings = self.store.settings(model_id, mode)
        words, attention = search(decoder, features, self.store.vocab, settings)
        watch.lap("decoder")
        times = {k: round(watch.times[k], 1) for k in ("photo", "encoder", "decoder")}
        looks = None if info["attention"] == "none" else np.asarray(attention, np.float64).round(4).tolist()
        return {"model": model_id, "mode": mode, "caption": join_words(words), "words": words, "attention": looks, "grid": spec["grid"],
                "width": width, "height": height, "milliseconds": {**times, "total": round(sum(times.values()), 1)}, "beams": settings.beam}
