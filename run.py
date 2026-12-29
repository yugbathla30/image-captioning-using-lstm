#!/usr/bin/env python3
"""Caption photos.

    python run.py                         open the app in the browser
    python run.py photo.jpg folder/       print a caption for each photo

The first start creates `.venv`, installs requirements.txt there and downloads the trained models. If the packages are
already installed in the Python that runs this file, no `.venv` is created.
"""
# This file must run on any Python 3.8 or newer, before anything is installed.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PACKAGES = ("onnxruntime", "numpy", "cv2", "PIL", "pillow_heif", "fastapi", "uvicorn", "python_multipart")
OLDEST, NEWEST = (3, 11), (3, 14)  # ONNX Runtime has ready-made packages for these


class SetupError(Exception):
    """Something the user can fix. The message says how."""


def parse(arguments: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python run.py", description="Write captions for photos. Without a photo, the app opens in the browser.")
    p.add_argument("photos", nargs="*", metavar="PHOTO", help="photos or folders with photos (JPEG, PNG, WebP, HEIC)")
    p.add_argument("--model", default="final", help="final (default), classic, or the id of another model in app/models")
    p.add_argument("--greedy", action="store_true", help="take the most likely word each time instead of beam search")
    p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto",
                   help="auto (default) uses an NVIDIA GPU if its packages are installed; gpu installs them first")
    p.add_argument("--json", action="store_true", help="print one JSON object per photo")
    p.add_argument("--port", type=int, help="port of the app (default: the first free one from 8000)")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    return p.parse_args(arguments)


# Installing ---------------------------------------------------------------------------------------

def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def has_packages() -> bool:
    return OLDEST <= sys.version_info[:2] <= NEWEST and all(importlib.util.find_spec(name) for name in PACKAGES)


def run(*command: object) -> None:
    subprocess.run([str(c) for c in command], check=True, stdout=sys.stderr)


def suitable_python() -> str | None:
    """This Python if ONNX Runtime supports it, or another one on this computer."""
    if OLDEST <= sys.version_info[:2] <= NEWEST:
        return sys.executable
    for minor in range(NEWEST[1], OLDEST[1] - 1, -1):
        for command in ([f"python3.{minor}"], ["py", f"-3.{minor}"]):
            if shutil.which(command[0]):
                found = subprocess.run([*command, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True)
                if found.returncode == 0:
                    return found.stdout.strip()
    return None


def create_venv() -> None:
    shutil.rmtree(VENV, ignore_errors=True)
    python = suitable_python()
    if python:
        try:
            run(python, "-m", "venv", VENV)
        except subprocess.CalledProcessError as error:
            raise SetupError("Python could not create a virtual environment. On Debian and Ubuntu, this helps:\n"
                             "  sudo apt install python3-venv") from error
        return
    # No Python that fits. uv can fetch one into the .venv folder, without touching the rest of the computer.
    say(f"Python {sys.version_info[0]}.{sys.version_info[1]} is not supported by ONNX Runtime. Getting Python 3.13 for this folder only.")
    with tempfile.TemporaryDirectory() as folder:
        helper = Path(folder) / "uv"
        run(sys.executable, "-m", "venv", helper)
        tools = helper / ("Scripts" if os.name == "nt" else "bin")
        run(tools / "python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "uv")
        os.environ["UV_PYTHON_INSTALL_DIR"] = str(VENV / "python")
        VENV.mkdir()
        run(tools / "uv", "python", "install", "--quiet", "--no-bin", "3.13")
        found = subprocess.run([str(tools / "uv"), "python", "find", "--managed-python", "3.13"], check=True, capture_output=True, text=True)
        run(found.stdout.strip(), "-m", "venv", VENV)


def ensure_venv(gpu: bool) -> None:
    wanted = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    done, gpu_done = VENV / "installed.txt", VENV / "installed-gpu.txt"
    pip = [VENV_PYTHON, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r"]
    if not (done.exists() and done.read_text() == wanted and VENV_PYTHON.exists()):
        say("Setting up. This happens once and takes a minute or two.")
        create_venv()
        say("Installing the packages from requirements.txt into .venv ...")
        run(*pip, ROOT / "requirements.txt")
        done.write_text(wanted)
    if gpu and not gpu_done.exists():
        if sys.platform == "darwin" or not shutil.which("nvidia-smi"):
            raise SetupError("--device gpu needs an NVIDIA GPU with its driver. None was found here. Leave the option out to use the CPU.")
        say("Installing the packages for the NVIDIA GPU (several GB) ...")
        run(VENV_PYTHON, "-m", "pip", "uninstall", "--quiet", "--yes", "onnxruntime")
        run(*pip, ROOT / "requirements-gpu.txt")
        gpu_done.write_text("")


# --------------------------------------------------------------------------------------------------

def main() -> int:
    arguments = sys.argv[1:]
    options = parse(arguments)
    try:
        inside = Path(sys.prefix).resolve() == VENV.resolve()
        if inside or has_packages():
            if not has_packages():
                raise SetupError("Packages are missing in this environment. Install them with:\n  pip install -r requirements.txt")
            sys.path.insert(0, str(ROOT / "app"))
            from launch import start

            return start(options)
        ensure_venv(options.device == "gpu")
        return subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), *arguments]).returncode
    except SetupError as error:
        say(f"\n{error}")
    except subprocess.CalledProcessError:
        say("\nThe setup did not finish. The message above says why. Check the internet connection, then run the same command again.")
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
