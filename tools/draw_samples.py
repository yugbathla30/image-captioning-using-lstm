"""Attention maps of one exported model for the sample photos, as static figures for the report.

    python tools/draw_samples.py path/to/app_models f2_strong_full_scst results/attention
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from captioning.heatmaps import draw_caption  # noqa: E402
from server.inference import prepare, read_photo, search  # noqa: E402
from server.models import ModelStore  # noqa: E402


def main(models: Path, name: str, out: Path) -> None:
    store = ModelStore(models)
    info = store.model(name)
    spec = store.registry["encoders"][info["encoder"]]
    out.mkdir(parents=True, exist_ok=True)
    for sample in json.loads((ROOT / "samples" / "samples.json").read_text()):
        photo = read_photo((ROOT / "samples" / sample["file"]).read_bytes())
        features = store.encoder(info["encoder"]).run(None, {"photo": prepare(photo, spec["input_size"])})[0]
        words, attention = search(store.decoder(name), features, store.vocab, store.settings(name, "beam"))
        draw_caption(photo, words, attention, out / sample["file"])
        print(sample["id"], " ".join(words))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
