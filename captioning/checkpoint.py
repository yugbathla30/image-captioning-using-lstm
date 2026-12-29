"""Checkpoints as plain .npz files.

They hold NumPy arrays only, so a run started on a TPU can continue on a GPU, and later stages can
read the weights without TensorFlow. A complete new file always exists before the old one is
touched, and `recover` picks it up if a session ends between the two steps.
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
from keras import ops


def to_numpy(variables) -> list[np.ndarray]:
    """Independent copies of the current values."""
    return [np.array(ops.convert_to_numpy(v), copy=True) for v in variables]


def _write(path: Path, arrays: dict[str, np.ndarray]) -> None:
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        # Google Drive keeps replaced files in its trash, where they still use up space. An emptied
        # file takes none.
        open(path, "wb").close()
    os.replace(partial, path)


def recover(path: Path) -> bool:
    """Finish an interrupted save if there was one. Returns whether a usable checkpoint exists."""
    partial = path.with_suffix(".partial")
    if (not path.exists() or path.stat().st_size == 0) and partial.exists():
        try:
            with np.load(partial) as z:
                z["meta"]
            os.replace(partial, path)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            partial.unlink()
    return path.exists() and path.stat().st_size > 0


def save_weights(path: Path, weights: list[np.ndarray], meta: dict) -> None:
    _write(Path(path), {**{f"w{i}": a for i, a in enumerate(weights)}, "meta": np.array(json.dumps(meta))})


def save_state(path: Path, model, optimizer, meta: dict, averages: list[np.ndarray] | None = None) -> None:
    arrays = {f"w{i}": a for i, a in enumerate(to_numpy(model.variables))}
    arrays |= {f"o{i}": a for i, a in enumerate(to_numpy(optimizer.variables))}
    arrays |= {f"a{i}": a for i, a in enumerate(averages or [])}
    _write(Path(path), {**arrays, "meta": np.array(json.dumps(meta))})


def _assign(variables, arrays: list[np.ndarray], what: str) -> None:
    shapes = [tuple(v.shape) for v in variables], [a.shape for a in arrays]
    if shapes[0] != shapes[1]:
        raise ValueError(f"{what} in this checkpoint do not match the model. Was the config changed?")
    for v, a in zip(variables, arrays):
        v.assign(a)


def _arrays(z, prefix: str) -> list[np.ndarray]:
    return [z[f"{prefix}{i}"] for i in range(sum(k[0] == prefix and k[1:].isdigit() for k in z.files))]


def load_weights(path: Path, model) -> dict:
    with np.load(path) as z:
        _assign(model.variables, _arrays(z, "w"), "The weights")
        return json.loads(str(z["meta"]))


def load_state(path: Path, model, optimizer) -> tuple[dict, list[np.ndarray] | None]:
    """Restore everything `save_state` wrote. Returns the metadata and the averaged weights."""
    with np.load(path) as z:
        _assign(model.variables, _arrays(z, "w"), "The weights")
        _assign(optimizer.variables, _arrays(z, "o"), "The optimizer values")
        return json.loads(str(z["meta"])), _arrays(z, "a") or None
