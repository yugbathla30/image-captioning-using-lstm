"""Does the app caption photos as well as the training code did? Compares both on stored validation photos.

    python tools/check_app.py app/models data/captions data/images runs/f2_strong_full_scst 1000
"""
from __future__ import annotations

import json
import sys
from itertools import chain, islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from captioning.metrics import official_scores  # noqa: E402
from captioning.records import parse_example, read_records  # noqa: E402
from server.main import Captioner  # noqa: E402
from server.models import ModelStore  # noqa: E402


def main(models: Path, captions: Path, images: Path, run: Path, photos: int) -> None:
    store = ModelStore(models)
    write, search = Captioner(store), store.search_name(run.name, "beam")
    stored = map(parse_example, chain.from_iterable(map(read_records, sorted(images.glob("val-*.tfrecord")))))
    app = {e["coco_id"]: " ".join(write(e["jpeg"], run.name, "beam")["words"]) for e in islice(stored, photos)}
    trained = json.loads((run / "predictions" / f"val_{search}.json").read_text())["captions"]
    people = json.loads((captions / "references.json").read_text())["val"]
    trained, people = ({i: every[str(i)] for i in app} for every in (trained, people))
    scores = {name: official_scores(people, written)[0] for name, written in (("app", app), ("training", trained))}
    print(f"{run.name}, {search}: the same caption for {sum(app[i] == trained[i] for i in app)} of {len(app)} photos")
    for name, values in scores.items():
        print(f"{name:9}", values)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), int(sys.argv[5]))
