"""Turns trained experiments into ONNX files and a registry for the web app.

Runs on Keras's PyTorch backend, whatever backend trained the model, and needs no GPU. The graphs come from the
same Keras code that trained the model, so there is no second version of the network that could differ.

    models/registry.json                every exported model with its measured scores
    models/vocab.json
    models/encoders/<name>.onnx         photo -> grid of features
    models/decoders/<run>/start.onnx    features -> what is computed once per photo
    models/decoders/<run>/step.onnx     previous words -> scores of the next word and the attention
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from .config import config_from_dict
from .dataset import CaptionData

LABELS = {"resnet50": "ResNet50", "inceptionv3": "InceptionV3", "efficientnetv2l": "EfficientNetV2-L",
          "convnext_base": "ConvNeXt-B", "convnext_large": "ConvNeXt-L"}
METRICS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]


def free_rows(model, rows: int) -> None:
    """Let a graph take any number of rows, where a row is one beam.

    PyTorch 2.11 writes the number of rows of the example into the graph, even when it was declared as free. The nodes work
    row by row, so only the declared sizes and outputs that are a constant table have to change.
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    for value in (*graph.input, *graph.output):
        first = value.type.tensor_type.shape.dim[0]
        if first.dim_value == rows:
            first.dim_param = "beams"
    constants = {t.name: t for t in graph.initializer}
    for name in [o.name for o in graph.output if o.name in constants]:  # the even attention of models without attention
        table = numpy_helper.to_array(constants[name])
        if not (table == table[:1]).all():
            raise ValueError(f"The constant output {name} differs between rows.")
        graph.initializer.remove(constants[name])
        graph.initializer.extend([numpy_helper.from_array(table[:1], f"{name}_row"),
                                  numpy_helper.from_array(np.array(table.shape[1:], np.int64), f"{name}_columns")])
        graph.node.extend([helper.make_node("Shape", [graph.input[0].name], [f"{name}_rows"], start=0, end=1),
                           helper.make_node("Concat", [f"{name}_rows", f"{name}_columns"], [f"{name}_shape"], axis=0),
                           helper.make_node("Expand", [f"{name}_row", f"{name}_shape"], [name])])


def _save_half(program, path: Path, rows: int | None = None) -> None:
    """Store large weights as float16, which halves the file. They are turned back into float32 when loaded."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = program.model_proto if hasattr(program, "model_proto") else onnx.load(program)
    if rows:
        free_rows(model, rows)
    graph, casts = model.graph, []
    for tensor in list(graph.initializer):
        if tensor.data_type != TensorProto.FLOAT or int(np.prod(tensor.dims)) < 1024:
            continue
        values, name = numpy_helper.to_array(tensor), tensor.name
        if np.abs(values).max() > 6e4:
            continue
        graph.initializer.remove(tensor)
        graph.initializer.append(numpy_helper.from_array(values.astype(np.float16), f"{name}_half"))
        casts.append(helper.make_node("Cast", [f"{name}_half"], [name], name=f"{name}_cast", to=TensorProto.FLOAT))
    nodes = [*casts, *graph.node]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def _to_onnx(module, inputs: tuple, path: Path, rows: int | None = None, **options) -> None:
    import logging
    import warnings

    import torch

    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _save_half(torch.onnx.export(module, inputs, dynamo=True, verbose=False, **options), path, rows)


def check_step(path: Path, step, inputs: list, names: list[str]) -> None:
    """The exported step must give the network's own numbers for one beam and for several."""
    import onnxruntime
    import torch

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    noise = torch.Generator().manual_seed(0)
    for rows in (1, 5):
        words = torch.arange(4, 4 + rows, dtype=torch.int32)
        rest = [x[:1].expand(rows, *x.shape[1:]) + 0.1 * torch.randn((rows, *x.shape[1:]), generator=noise) for x in inputs[1:]]
        with torch.no_grad():
            expected = [x.numpy() for x in step(words, *rest)]
        given = session.run(None, {n: x.numpy() for n, x in zip(names, (words, *rest))})
        for name, a, b in zip([o.name for o in session.get_outputs()], expected, given):
            if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=0.02 * max(1.0, float(np.abs(a).max(initial=0)))):
                raise RuntimeError(f"{path}: the output {name} is wrong for {rows} beam(s).")


def export_encoder(name: str, path: Path, weights: str | None) -> None:
    import torch

    from .encoders import BACKBONES, build_encoder

    encoder, size = build_encoder(name, weights, output_dtype="float32"), BACKBONES[name].input_size

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = encoder

        def forward(self, photo):
            return self.net(photo, training=False)

    photo = torch.zeros((1, size, size, 3), dtype=torch.uint8)
    _to_onnx(Encoder(), (photo,), path, input_names=["photo"], output_names=["features"])


def export_decoder(run_dir: Path, data: CaptionData, folder: Path) -> dict:
    """Write both graphs of one experiment. Returns the names of their inputs and outputs."""
    import torch

    from . import checkpoint
    from .decoder import build_decoder
    from .encoders import BACKBONES

    cfg = config_from_dict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    spec = BACKBONES[cfg.encoder]
    model = build_decoder(cfg, len(data.vocab), spec.regions, spec.dim)
    meta = checkpoint.load_weights(run_dir / "best.npz", model)
    if meta["split_hash"] != data.summary["split_hash"]:
        raise ValueError(f"{run_dir.name} was trained on a different split.")

    class Start(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = model

        def forward(self, features):
            memory, state = self.net.start(features)
            return (*memory, *state)

    class Step(torch.nn.Module):
        def __init__(self, memories: int):
            super().__init__()
            self.net, self.memories = model, memories

        def forward(self, words, *rest):
            memory, state = list(rest[: self.memories]), list(rest[self.memories:])
            out, state, alpha = self.net.step(self.net.embed(words), state, memory)
            return (self.net.to_logits(out), alpha, *state)

    features = torch.zeros((1, spec.regions, spec.dim))
    with torch.no_grad():
        memory, state = model.start(features)
    memory_names, state_names = [f"memory{i}" for i in range(len(memory))], [f"state{i}" for i in range(len(state))]
    _to_onnx(Start(), (features,), folder / "start.onnx", input_names=["features"], output_names=memory_names + state_names)
    rows = 3  # any number that is not 1, which the exporter would treat as fixed
    inputs = [torch.zeros(rows, dtype=torch.int32)] + [torch.repeat_interleave(x, rows, 0) for x in (*memory, *state)]
    beams = torch.export.Dim("beams", min=1, max=64)
    step, names = Step(len(memory)), ["words"] + memory_names + state_names
    _to_onnx(step, tuple(inputs), folder / "step.onnx", rows, input_names=names,
             output_names=["logits", "attention"] + [f"next_{s}" for s in state_names],
             dynamic_shapes={"words": {0: beams}, "rest": tuple({0: beams} for _ in inputs[1:])})
    check_step(folder / "step.onnx", step, inputs, names)
    return {"memory": memory_names, "state": state_names, "epoch": meta["epoch"],
            "parameters": int(sum(np.prod(v.shape) for v in model.trainable_variables))}


def describe(run_dir: Path) -> dict:
    """What the web app needs to know about one experiment. All numbers come from files written by the scorer."""
    cfg = config_from_dict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    history = json.loads((run_dir / "history.json").read_text())
    scores = {}
    for split in ("val", "test"):
        for path in sorted((run_dir / "metrics").glob(f"{split}_*.json")):
            m = json.loads(path.read_text())
            scores.setdefault(split, {})[m["search_name"]] = {"images": m["images"], "search": m["search"], **{k: m["scores"][k] for k in METRICS}}
    return {"id": run_dir.name, "stage": cfg.stage, "description": cfg.description, "encoder": cfg.encoder, "cell": cfg.cell,
            "attention": cfg.attention, "layers": 2 if cfg.decoder == "two_layer" else 1, "train_images": cfg.train_images,
            "reward_tuned": cfg.scst, "recipe": "modern" if cfg.weight_decay or cfg.scst else "basic",
            "scheduled_sampling": cfg.scheduled_sampling > 0, "seed": cfg.seed,
            "hardware": next((h["hardware"] for h in history if "hardware" in h), None), "scores": scores}


def export_app(runs: Path, data: CaptionData, out: Path, weights: dict[str, str | None], log: Callable[[str], None] = print,
               names: list[str] | None = None) -> None:
    """Export every trained and scored experiment. Files that exist already are kept."""
    from .encoders import BACKBONES

    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(data.directory / "vocab.json", out / "vocab.json")
    models, encoders = [], {}
    for run_dir in sorted(p.parent for p in Path(runs).glob("*/best.npz")):
        if names and run_dir.name not in names:
            continue
        if not (run_dir / "finished.json").exists() or not list(run_dir.glob("metrics/val_*.json")):
            log(f"{run_dir.name}: skipped, it is not finished or not scored")
            continue
        entry, folder = describe(run_dir), out / "decoders" / run_dir.name
        if entry["seed"] != 1 and not names:
            continue  # repeats show how much a score varies; the app needs each model once
        spec, name = BACKBONES[entry["encoder"]], entry["encoder"]
        encoder = out / "encoders" / f"{name}.onnx"
        if not encoder.exists():
            log(f"exporting the {name} encoder ...")
            export_encoder(name, encoder, weights.get(name, "imagenet"))
        encoders[name] = {"label": LABELS[name], "input_size": spec.input_size, "grid": spec.grid, "megabytes": round(encoder.stat().st_size / 1e6)}
        if not (folder / "graph.json").exists():
            log(f"exporting {run_dir.name} ...")
            graph = export_decoder(run_dir, data, folder)
            (folder / "graph.json").write_text(json.dumps(graph))
        entry |= json.loads((folder / "graph.json").read_text())
        entry["megabytes"] = round(sum(f.stat().st_size for f in folder.glob("*.onnx")) / 1e6)
        models.append(entry)
    registry = {"split": data.summary["split_hash"], "scorer": "pycocoevalcap", "encoders": encoders, "models": models}
    (out / "registry.json").write_text(json.dumps(registry, indent=1))
    log(f"{len(models)} models and {len(encoders)} encoders in {out}")
