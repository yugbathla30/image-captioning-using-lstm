"""What `python run.py` does once the packages are there: the app in the browser, or captions in the terminal."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("MODELS_DIR", ROOT / "app" / "models"))
ARCHIVE = "https://github.com/yugbathla30/image-captioning-using-lstm/releases/download/v1.0/app-models.zip"
ARCHIVE_SHA256 = "36c8157dc6edd77a99b594578110023dfad01460ba5a8234d29910e6cfd336fd"
LOCAL_ARCHIVE = ROOT / "app-models.zip"
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".gif", ".tif", ".tiff"}


class Problem(Exception):
    """Something the user can fix. The message says how."""


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# The trained models -------------------------------------------------------------------------------

def download(address: str, target: Path) -> str:
    """Save a file, show the progress and return its SHA-256."""
    digest, received, shown = hashlib.sha256(), 0, -1
    with urllib.request.urlopen(address, timeout=60) as source, open(target, "wb") as file:
        total = int(source.headers.get("Content-Length") or 0)
        while block := source.read(1 << 20):
            file.write(block)
            digest.update(block)
            received += len(block)
            step = 10 * received // total if total else -1
            if step > shown:
                shown = step
                say(f"  {10 * step}% of {total / 1e6:.0f} MB")
    if total and received != total:
        raise OSError("the connection was lost")
    return digest.hexdigest()


def ensure_models() -> None:
    if (MODELS / "registry.json").exists():
        return
    address = os.environ.get("MODELS_ZIP", ARCHIVE)
    by_hand = f"Download {ARCHIVE}\nin your browser, put it next to run.py as {LOCAL_ARCHIVE.name}, and run the same command again."
    MODELS.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(MODELS.parent).free < 1e9:
        raise Problem("The trained models need 1 GB of free disk space during the setup.")
    try:
        with tempfile.TemporaryDirectory(dir=MODELS.parent) as folder:
            archive = LOCAL_ARCHIVE
            if archive.exists():
                say(f"Unpacking {archive.name} ...")
            else:
                say("Downloading the trained models. This happens once.")
                archive = Path(folder) / "models.zip"
                if download(address, archive) != ARCHIVE_SHA256:
                    raise Problem(f"The downloaded models are damaged or not the expected version. Run the same command again.\nIf that does not help: {by_hand}")
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            unpacked = Path(folder) / "models"
            if not (unpacked / "registry.json").exists():
                raise Problem(f"{archive.name} does not contain the trained models. {by_hand}")
            if MODELS.exists():
                shutil.rmtree(MODELS)  # left over from an interrupted start: it has no registry
            unpacked.rename(MODELS)
    except urllib.error.HTTPError as error:
        raise Problem(f"The trained models could not be downloaded (error {error.code}).\n{by_hand}") from error
    except (OSError, zipfile.BadZipFile) as error:
        raise Problem(f"The trained models could not be installed: {error}\n{by_hand}") from error


# Captions in the terminal --------------------------------------------------------------------------

def find_photos(paths: list[str]) -> list[Path]:
    photos = []
    for path in map(Path, paths):
        if path.is_dir():
            inside = sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_TYPES)
            if not inside:
                say(f"{path}: there are no photos in this folder")
            photos += inside
        else:
            photos.append(path)
    return photos


def caption_photos(options) -> int:
    from server.inference import BadPhoto, device_name
    from server.models import ModelStore
    from server.pipeline import Pipeline

    store = ModelStore(MODELS, device=options.device)
    model = {"final": store.best(), "classic": "s0_classic"}.get(options.model, options.model)
    if model not in store.models:
        raise Problem(f"There is no model called {options.model}. Choose final, classic or one of: {', '.join(sorted(store.models))}")
    photos, pipeline, failed = find_photos(options.photos), Pipeline(store), 0
    for n, path in enumerate(photos):
        try:
            result = pipeline(path.read_bytes(), model, "greedy" if options.greedy else "beam")
        except FileNotFoundError:
            failed += 1
            say(f"{path}: this file does not exist")
            continue
        except (BadPhoto, OSError) as error:
            failed += 1
            say(f"{path}: {error}")
            continue
        if options.json:
            print(json.dumps({"photo": str(path), "caption": result["caption"], "model": model, "milliseconds": result["milliseconds"]["total"]},
                             ensure_ascii=False), flush=True)
        else:
            if n == failed:
                say(f"Model: {options.model}, running on the {device_name(store.encoder(store.model(model)['encoder']))}\n")
            print(f"{path}\n  {result['caption']}", flush=True)
    return 1 if failed or not photos else 0


# The app -------------------------------------------------------------------------------------------

def is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def run_app(options) -> int:
    import uvicorn

    ports = [options.port] if options.port else range(8000, 8100)
    port = next((p for p in ports if is_free(p)), None)
    if port is None:
        raise Problem(f"Port {options.port} is in use. Choose another one, or leave out --port." if options.port else "The ports 8000 to 8099 are all in use.")
    address = f"http://127.0.0.1:{port}"
    os.environ.update(MODELS_DIR=str(MODELS), DEVICE=options.device)

    def open_when_ready() -> None:
        while True:
            try:
                urllib.request.urlopen(f"{address}/api/health", timeout=2)
                break
            except OSError:
                time.sleep(0.3)
        say(f"\nThe app is running at {address}\nIt only works on this computer. Press Ctrl-C or close this window to stop it.")
        if not options.no_browser:
            webbrowser.open(address)

    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("server.main:app", app_dir=str(ROOT / "app"), host="127.0.0.1", port=port, log_level="warning")
    return 0


def start(options) -> int:
    try:
        if options.device == "gpu":
            import onnxruntime

            if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
                raise Problem("The GPU packages are not installed here. Install them with:\n"
                              "  pip uninstall -y onnxruntime\n  pip install -r requirements-gpu.txt")
        ensure_models()
        return caption_photos(options) if options.photos else run_app(options)
    except Problem as problem:
        say(f"\n{problem}")
    except KeyboardInterrupt:
        return 130
    return 1
