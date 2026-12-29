"""The trained models: which ones exist, loading them when needed, and forgetting the ones not in use."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path

from .inference import GREEDY, Decoder, Settings, Vocabulary, open_session

# A model takes about twice its file size in memory, because weights are stored as float16 and used as float32.
MEMORY_FACTOR = 2.2


class UnknownModel(KeyError):
    pass


class ModelStore:
    """Opens models on first use and keeps the recently used ones within a memory budget."""

    def __init__(self, folder: Path, budget_mb: int = 1500, device: str = "auto"):
        self.folder, self.budget, self.device = Path(folder), budget_mb, device
        self._open: OrderedDict[str, tuple[object, float]] = OrderedDict()
        self._lock = threading.Lock()
        self.registry = json.loads((self.folder / "registry.json").read_text())
        self.vocab = Vocabulary(self.folder / "vocab.json")
        self.models = {m["id"]: m for m in self.registry["models"]}
        if not self.models:
            raise RuntimeError(f"{self.folder} contains no trained models. Run `python -m captioning export` first.")

    def _get(self, key: str, megabytes: float, load) -> object:
        with self._lock:
            if key in self._open:
                self._open.move_to_end(key)
                return self._open[key][0]
            size = MEMORY_FACTOR * megabytes
            while self._open and sum(s for _, s in self._open.values()) + size > self.budget:
                self._open.popitem(last=False)
            self._open[key] = (load(), size)
            return self._open[key][0]

    def is_loaded(self, model_id: str) -> bool:
        return f"encoder/{self.model(model_id)['encoder']}" in self._open and f"decoder/{model_id}" in self._open

    def model(self, model_id: str) -> dict:
        if model_id not in self.models:
            raise UnknownModel(model_id)
        return self.models[model_id]

    def encoder(self, name: str):
        info = self.registry["encoders"][name]
        return self._get(f"encoder/{name}", info["megabytes"], lambda: open_session(self.folder / "encoders" / f"{name}.onnx", self.device))

    def decoder(self, model_id: str) -> Decoder:
        info = self.model(model_id)
        return self._get(f"decoder/{model_id}", info["megabytes"], lambda: Decoder(self.folder / "decoders" / model_id, self.device))

    # Searches and their scores

    def search_name(self, model_id: str, search: str) -> str:
        """The app offers "greedy" and "beam". Beam means the tuned settings where a model has them."""
        if search == "greedy":
            return "greedy"
        return "tuned" if "tuned" in self.model(model_id)["scores"]["val"] else "beam5"

    def settings(self, model_id: str, search: str) -> Settings:
        name = self.search_name(model_id, search)
        return GREEDY if name == "greedy" else Settings(**self.model(model_id)["scores"]["val"][name]["search"])

    def best(self) -> str:
        """The model with the highest validation CIDEr."""
        return max(self.models, key=lambda i: self.models[i]["scores"]["val"][self.search_name(i, "beam")]["CIDEr"])

    def shown_split(self) -> str:
        """The page shows test scores once every model has them, and validation scores until then."""
        return "test" if all("test" in m["scores"] for m in self.models.values()) else "val"

    def catalogue(self) -> dict:
        """What the page needs to build its controls and tables."""
        split = self.shown_split()
        models = [{k: m[k] for k in ("id", "encoder", "cell", "attention", "layers", "train_images", "recipe", "reward_tuned", "seed", "parameters",
                                    "megabytes")}
                  | {"scheduled_sampling": m.get("scheduled_sampling", False),
                     "scores": {s: m["scores"][split].get(self.search_name(m["id"], s)) for s in ("greedy", "beam")}}
                  for m in self.models.values()]
        return {"models": models, "encoders": self.registry["encoders"], "best": self.best(),
                "scored_split": split, "scored_photos": next(iter(self.models.values()))["scores"][split]["greedy"]["images"]}
