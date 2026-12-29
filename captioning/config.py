"""Experiment configuration.

Each experiment is one YAML file in `configs/`. A file can say `extends: other_name`, so an
ablation config contains only the change it tests.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

# Input size in pixels, regions per side and numbers per region of each backbone's feature grid
GRIDS = {"resnet50": (224, 7, 2048), "inceptionv3": (299, 8, 2048), "efficientnetv2l": (384, 12, 1280),
         "convnext_base": (384, 12, 1024), "convnext_large": (384, 12, 1536)}


@dataclass(frozen=True)
class Config:
    name: str
    description: str = ""
    stage: str = ""  # label used in the ablation table, e.g. "1. Full training split"
    compare_to: str | None = None  # experiment that gains are measured against; default: the parent

    # Data
    train_images: int | None = 30_000  # None = the full Karpathy training split
    captions_per_image: int = 5

    # Model
    encoder: str = "resnet50"
    decoder: str = "single"  # "single" (Show, Attend and Tell) or "two_layer" (Up-Down)
    cell: str = "lstm"
    attention: str = "bahdanau"
    attention_scaling: bool = False  # Luong only: divide the scores by the square root of their size
    embed_dim: int = 512
    units: int = 512
    attention_dim: int = 512
    feature_dim: int = 1024  # projection size, used by the two-layer decoder only
    dropout: float = 0.5

    # Optimisation. Batch sizes are global, so one config means the same thing on any hardware.
    batch_images: int = 64
    epochs: int = 20
    patience: int = 4  # epochs without a better validation CIDEr before stopping
    learning_rate: float = 5e-4
    schedule: str = "constant"  # or "warmup_cosine"
    warmup_epochs: float = 1.0
    weight_decay: float = 0.0
    clip_norm: float = 5.0
    label_smoothing: float = 0.0
    attention_reg: float = 1.0  # doubly stochastic attention penalty
    ema: float = 0.0  # per-step momentum of the weight average that is scored and kept, 0 = off
    scheduled_sampling: float = 0.0  # highest probability of feeding back the model's own word
    scheduled_sampling_epochs: int = 10  # epochs over which that probability ramps up

    # Reinforcement fine-tuning
    scst: bool = False
    scst_samples: int = 5
    init_from: str | None = None  # run whose best weights are the starting point

    seed: int = 1

    @property
    def run_name(self) -> str:
        return self.name if self.seed == 1 else f"{self.name}_seed{self.seed}"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _read(name: str, config_dir: Path) -> dict:
    values = yaml.safe_load((config_dir / f"{name}.yaml").read_text()) or {}
    parent = values.pop("extends", None)
    merged = _read(parent, config_dir) if parent else {}
    merged.update(values)
    merged["name"] = name
    merged["compare_to"] = values.get("compare_to") or values.get("init_from") or parent
    return merged


def load_config(name: str, config_dir: Path | str = CONFIG_DIR, **overrides) -> Config:
    """Load `<config_dir>/<name>.yaml`, apply its parents, then the overrides."""
    values = _read(name, Path(config_dir))
    values.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(values) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f"Unknown settings in config '{name}': {sorted(unknown)}")
    return Config(**values)


def config_from_dict(values: dict) -> Config:
    known = {f.name for f in dataclasses.fields(Config)}
    return Config(**{k: v for k, v in values.items() if k in known})
