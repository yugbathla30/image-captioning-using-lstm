"""The way from `python run.py` to a caption."""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import launch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import run  # noqa: E402


@pytest.fixture
def models(world, monkeypatch):
    monkeypatch.setattr(launch, "MODELS", world[0] / "models")


@pytest.fixture
def folder(tmp_path, photo):
    (tmp_path / "photos").mkdir()
    for name in ("a.png", "b.png"):
        (tmp_path / "photos" / name).write_bytes(photo)
    (tmp_path / "photos" / "notes.txt").write_text("not a photo")
    return tmp_path


def test_every_photo_of_a_folder_gets_a_caption(models, folder, capsys):
    assert launch.start(run.parse([str(folder / "photos"), "--json"])) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [Path(x["photo"]).name for x in lines] == ["a.png", "b.png"] and all(x["caption"] for x in lines)


def test_one_bad_file_does_not_stop_the_others(models, folder, capsys):
    code = launch.start(run.parse([str(folder / "missing.jpg"), str(folder / "photos/notes.txt"), str(folder / "photos/a.png"), "--greedy"]))
    out, err = capsys.readouterr()
    assert code == 1 and out.startswith(str(folder / "photos/a.png")) and "on the CPU" in err
    assert "missing.jpg: this file does not exist" in err and "notes.txt: This file could not be read as a photo" in err


def test_unknown_models_and_empty_folders_are_explained(models, folder, capsys):
    assert launch.start(run.parse([str(folder / "photos/a.png"), "--model", "gpt"])) == 1
    assert "Choose final, classic or one of: single_gru_bahdanau" in capsys.readouterr().err
    (folder / "empty").mkdir()
    assert launch.start(run.parse([str(folder / "empty")])) == 1
    assert "no photos in this folder" in capsys.readouterr().err


def archive(world, path):
    with zipfile.ZipFile(path, "w") as z:
        for file in (world[0] / "models").rglob("*"):
            z.write(file, Path("models") / file.relative_to(world[0] / "models"))


def test_missing_models_are_downloaded_and_checked(world, tmp_path, monkeypatch, capsys):
    archive(world, tmp_path / "online.zip")
    monkeypatch.setattr(launch, "MODELS", tmp_path / "app" / "models")
    monkeypatch.setattr(launch, "LOCAL_ARCHIVE", tmp_path / "app-models.zip")
    monkeypatch.setenv("MODELS_ZIP", (tmp_path / "online.zip").as_uri())
    with pytest.raises(launch.Problem, match="damaged"):
        launch.ensure_models()
    assert list((tmp_path / "app").iterdir()) == [], "nothing half-finished stays behind"
    monkeypatch.setattr(launch, "ARCHIVE_SHA256", hashlib.sha256((tmp_path / "online.zip").read_bytes()).hexdigest())
    launch.ensure_models()
    assert (tmp_path / "app/models/registry.json").exists() and [p.name for p in (tmp_path / "app").iterdir()] == ["models"]


def test_models_next_to_the_launcher_need_no_internet(world, tmp_path, monkeypatch):
    archive(world, tmp_path / "app-models.zip")
    monkeypatch.setattr(launch, "MODELS", tmp_path / "models")
    monkeypatch.setattr(launch, "LOCAL_ARCHIVE", tmp_path / "app-models.zip")
    monkeypatch.setenv("MODELS_ZIP", "http://127.0.0.1:9/nothing.zip")
    launch.ensure_models()
    assert (tmp_path / "models/vocab.json").exists()


def test_no_connection_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "MODELS", tmp_path / "models")
    monkeypatch.setattr(launch, "LOCAL_ARCHIVE", tmp_path / "app-models.zip")
    monkeypatch.setenv("MODELS_ZIP", "http://127.0.0.1:9/nothing.zip")
    with pytest.raises(launch.Problem, match="put it next to run.py"):
        launch.ensure_models()


def test_the_launcher_needs_no_packages(tmp_path):
    """The help works in a Python without any packages, before anything is installed."""
    shutil.copy(ROOT / "run.py", tmp_path)
    result = subprocess.run([sys.executable, "-I", "-S", str(tmp_path / "run.py"), "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "--device" in result.stdout and not (tmp_path / ".venv").exists()
