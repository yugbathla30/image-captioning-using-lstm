"""Ablation table, built only from metric files written by `score`."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

COLUMNS = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"]


def collect(runs_dir: Path, split: str) -> list[dict]:
    """Every scored result of a split, with seeds of one experiment merged."""
    found: dict[tuple[str, str, str], list[dict]] = {}
    for path in sorted(Path(runs_dir).glob(f"*/metrics/{split}_*.json")):
        m = json.loads(path.read_text())
        found.setdefault((m["stage"], m["experiment"], m["search_name"]), []).append(m)
    hashes = {m["split_hash"] for ms in found.values() for m in ms}
    if len(hashes) > 1:
        raise ValueError(f"These runs used different data splits and cannot be compared: {sorted(hashes)}")
    rows = []
    for (stage, experiment, search), ms in sorted(found.items()):
        row = {"stage": stage, "experiment": experiment, "search": search, "seeds": len(ms),
               "compare_to": ms[0].get("compare_to"), "images": ms[0]["images"]}
        for c in COLUMNS:
            values = [m["scores"][c] for m in ms if c in m["scores"]]
            if len(values) == len(ms):
                row[c] = statistics.mean(values)
                row[f"{c} sd"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def _cell(row: dict, column: str) -> str:
    if column not in row:
        return ""
    sd = row.get(f"{column} sd")
    return f"{row[column]:.4f}" + (f" ± {sd:.4f}" if sd is not None else "")


def markdown(rows: list[dict], split: str) -> str:
    if not rows:
        return f"No scored results for the {split} split yet.\n"
    columns = [c for c in COLUMNS if any(c in r for r in rows)]
    lines = ["| Stage | Search | Seeds | " + " | ".join(columns) + " | CIDEr gain | over |",
             "|---|---|---|" + "---|" * (len(columns) + 2)]
    known = {(r["experiment"], r["search"]): r for r in rows}
    for r in rows:
        base = known.get((r["compare_to"], r["search"]))
        gain = f"{r['CIDEr'] - base['CIDEr']:+.4f}" if base else ""
        lines.append(f"| {r['stage'] or r['experiment']} | {r['search']} | {r['seeds']} | "
                     + " | ".join(_cell(r, c) for c in columns) + f" | {gain} | {base['experiment'] if base else ''} |")
    lines += ["", f"Measured on the {rows[0]['images']} images of the Karpathy {split} split with pycocoevalcap. "
                  "Gain compares each row with the named experiment, using the same search."]
    return "\n".join(lines) + "\n"


def search_table(rows: list[dict]) -> str:
    """What beam search adds to each model, and what tuning its settings adds on top."""
    models: dict[str, dict[str, dict]] = {}
    for r in rows:
        models.setdefault(r["experiment"], {})[r["search"]] = r
    lines = ["| Model | Greedy | Beam search 5 | Tuned beam search |", "|---|---|---|---|"]
    for name, by_search in models.items():
        cells = [f"{by_search[s]['CIDEr']:.4f} / {by_search[s]['BLEU-4']:.4f}" if s in by_search else "" for s in ("greedy", "beam5", "tuned")]
        lines.append(f"| {next(iter(by_search.values()))['stage'] or name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nEach cell shows CIDEr / BLEU-4.\n"


def write_report(runs_dir: Path, out_dir: Path) -> str:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = ["# Ablation report", ""]
    for split, title in (("val", "Validation (used for every choice)"), ("test", "Test (used at the end)")):
        rows = collect(runs_dir, split)
        parts += [f"## {title}", "", markdown(rows, split), ""]
        if rows:
            parts += ["### What the search adds", "", search_table(rows), ""]
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out_dir / f"ablation_{split}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, keys)
                writer.writeheader()
                writer.writerows(rows)
    text = "\n".join(parts)
    (out_dir / "ablation.md").write_text(text)
    return text
