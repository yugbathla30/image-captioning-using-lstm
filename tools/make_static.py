"""Build a copy of the web page that needs no server, for a portfolio or GitHub Pages.

    python tools/make_static.py path/to/app_models site

The models caption the sample photos now, and the page shows those captions. Uploading needs the full app.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import build_pages

ROOT = Path(__file__).resolve().parent.parent


def main(models: Path, out: Path) -> None:
    sys.path.insert(0, str(ROOT / "app"))
    from server.main import SAMPLES, Captioner, load_samples
    from server.models import ModelStore

    store = ModelStore(models, budget_mb=1500)
    captioner, samples, catalogue = Captioner(store), load_samples(), store.catalogue()
    captions = {}
    for model in catalogue["models"]:
        Captioner(store)((SAMPLES / samples[0]["file"]).read_bytes(), model["id"], "beam")  # the first run is always slower
        for sample in samples:
            photo = (SAMPLES / sample["file"]).read_bytes()
            for mode in ("greedy", "beam"):
                result = captioner(photo, model["id"], mode)
                captions[f"sample-{sample['id']}|{model['id']}|{mode}"] = result
        print(f"{model['id']}: {len(samples)} photos captioned", flush=True)

    out = out.resolve()
    subprocess.run(["npx", "vite", "build", "--base", "./", "--outDir", str(out), "--emptyOutDir", "--logLevel", "warn"],
                   cwd=ROOT / "app/web", env={**os.environ, "VITE_STATIC": "1"}, check=True)
    (out / "answers.json").write_text(json.dumps({"setup": {**catalogue, "samples": samples, "max_upload_mb": 0}, "captions": captions},
                                                 separators=(",", ":")))
    shutil.copytree(SAMPLES, out / "samples", ignore=shutil.ignore_patterns("*.json"))
    build_pages.main(out)
    (out / ".nojekyll").touch()
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
