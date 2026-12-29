"""The charts of the README. Every number comes from the measured results in `results/`."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime

import numpy as np
import yaml
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from .style import ROOT, box, save, text, width_of

sys.path.insert(0, str(ROOT))

from captioning.config import GRIDS  # noqa: E402
from captioning.dataset import KARPATHY_SIZES  # noqa: E402

RESULTS = ROOT / "results"
LEFT, RIGHT = 10, 990
ALL_PHOTOS = KARPATHY_SIZES["train"]
WHITE, BLACK = "#ffffff", "#101418"  # for text on a coloured area
SEEDS = {"s0_classic": ["s0_classic", "s0_classic_seed2", "s0_classic_seed3"], "k2_recipe_30k": ["k2_recipe_30k", "k2_recipe_30k_seed2", "k2_recipe_30k_seed3"]}


# What was measured ---------------------------------------------------------------------------------

def cider() -> dict[tuple[str, str], float]:
    """Test CIDEr of every experiment and search, averaged over its seeds."""
    with open(RESULTS / "ablation_test.csv") as f:
        return {(row["experiment"], row["search"]): float(row["CIDEr"]) for row in csv.DictReader(f)}


def spread(experiment: str, search: str) -> float:
    """The largest difference between two seeds of the same experiment."""
    runs = [json.loads((RESULTS / "scores" / run / f"test_{search}.json").read_text()) for run in SEEDS[experiment]]
    values = [run.get("scores", run)["CIDEr"] for run in runs]
    return max(values) - min(values)


def history(experiment: str) -> tuple[list[int], list[float]]:
    """Validation CIDEr after every epoch, averaged over the seeds."""
    runs = [json.loads((RESULTS / "scores" / run / "history.json").read_text()) for run in SEEDS.get(experiment, [experiment])]
    return [e["epoch"] for e in runs[0]], np.mean([[e["val_cider"] for e in run] for run in runs], 0).tolist()


def config(experiment: str) -> dict:
    return yaml.safe_load((RESULTS / "scores" / experiment / "config.yaml").read_text())


# What the charts share -----------------------------------------------------------------------------

def words(ax, x, y, line: str, size: float = 17, *style, **more) -> None:
    """One line of text whose capitals and digits are centred on y, so that it sits level with the marks beside it."""
    text(ax, x, y + 0.35 * size, line, size, *style, va="baseline", **more)


def beside(ax, t, x, y, line: str, ground, size: float = 17, weight: str = "bold", color=None) -> float:
    """Words next to a mark. The grid stops where they stand. Returns where they end."""
    end = x + width_of(line, size, weight)
    box(ax, x - 4, y - 11, end - x + 8, 22, ground, radius=0, z=2)
    words(ax, x, y, line, size, weight, theme=t, color=color)
    return end


def heading(ax, t, title: str, note: str, x: float = LEFT, y: float = 20) -> None:
    words(ax, x, y, title, 21, "bold", theme=t)
    words(ax, x, y + 28, note, 16, color=t.soft)


def scale(low: float, high: float, start: float, end: float):
    return lambda value: start + (value - low) / (high - low) * (end - start)


def rule(ax, t, x1, y1, x2, y2) -> None:
    ax.plot([x1, x2], [y1, y2], color=t.line, linewidth=0.72, zorder=1.5, solid_capstyle="butt")


def dot(ax, x, y, fill, ground, radius: float = 6) -> None:
    ax.add_patch(Circle((x, y), radius + 2, facecolor=ground, edgecolor="none", zorder=5))
    ax.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor="none", zorder=5))


def legend(ax, t, items: list[tuple], y: float = 20) -> None:
    """Names at the right end of the title line. Each item brings the function that draws its mark around (x, y)."""
    x = RIGHT
    for name, mark in reversed(items):
        x -= width_of(name, 15)
        words(ax, x, y, name, 15, color=t.soft)
        mark(x - 14, y)
        x -= 44


def on(fill) -> str:
    """White or black, whichever reads better on this colour."""
    parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill)]
    light = np.dot(parts, (0.2126, 0.7152, 0.0722))
    return WHITE if 1.05 / (light + 0.05) > (light + 0.05) / 0.056 else BLACK


# The charts ----------------------------------------------------------------------------------------

def steps() -> None:
    """What each change adds, one after the other, every model scored with the same search."""
    score, photos = cider(), config("s0_classic")["train_images"]
    units = [config(e)["units"] for e in ("k2_recipe_30k", "k3_two_layer_30k")]
    size, regions = zip(*(GRIDS[config(e)["encoder"]][:2] for e in ("s0_classic", "k1_backbone_30k")))
    rows = [("s0_classic", "Classic model", "ResNet50, one LSTM layer, Bahdanau attention"),
            ("k1_backbone_30k", "ConvNeXt-B instead of ResNet50", f"{size[1]} px and {regions[1]} × {regions[1]} regions, before {size[0]} px and {regions[0]} × {regions[0]}"),
            ("k2_recipe_30k", "Newer training recipe", "AdamW, cosine schedule, label smoothing, EMA"),
            ("k3_two_layer_30k", "Two LSTM layers instead of one", f"one looks, one writes, {units[1]:,} units each instead of {units[0]}"),
            ("f1_strong_full", "All the training photos", f"{ALL_PHOTOS / photos:.1f} times as many, everything else the same"),
            ("f2_strong_full_scst", "CIDEr fine-tuning (SCST)", "rewards whole captions that score well")]
    values = [score[row[0], "beam5"] for row in rows]
    x = scale(0.8, 1.4, 412, 884)
    blocks = [(78, 0, 4, f"{photos:,} training photos"), (354, 4, 6, f"{ALL_PHOTOS:,} training photos")]
    first, height = 44, 56

    def paint(ax, t):
        heading(ax, t, "What each change adds", f"Test CIDEr, 5 beams for every model. With the tuned search, the last two reach "
                f"{score['f1_strong_full', 'tuned']:.3f} and {score['f2_strong_full_scst', 'tuned']:.3f}.")
        ys = {}
        for top, start, end, label in blocks:
            bottom = top + first + (end - start) * height - 2
            box(ax, LEFT, top, RIGHT - LEFT, bottom - top, t.card)
            words(ax, LEFT + 16, top + 22, label, 15, "medium", color=t.soft)
            for tick in np.arange(0.8, 1.35, 0.1):
                rule(ax, t, x(tick), top + first - 6, x(tick), bottom - 8)
            ys |= {i: top + first + (i - start + 0.5) * height - 4 for i in range(start, end)}
        words(ax, RIGHT - 16, blocks[0][0] + 22, "CIDEr", 15, "medium", color=t.soft, ha="right")
        for tick in np.arange(0.8, 1.35, 0.1):
            words(ax, x(tick), blocks[1][0] + first + 2 * height + 15, f"{tick:.1f}", 15, color=t.soft, ha="center")
        for i, ((name, title, detail), value) in enumerate(zip(rows, values)):
            y = ys[i]
            words(ax, LEFT + 16, y - 11, title, 17, "medium", theme=t)
            words(ax, LEFT + 16, y + 12, detail, 15, color=t.soft)
            words(ax, RIGHT - 16, y, f"{value:.3f}", 17, "medium", theme=t, ha="right")
            if i == 0:
                dot(ax, x(value), y, t.soft, t.card)
                continue
            gain, before = value - values[i - 1], values[i - 1]
            chance = name in SEEDS and gain < spread(name, "beam5")
            colour = t.soft if chance else t.blue
            rule(ax, t, x(before), ys[i - 1] + 8, x(before), y)
            if x(value) - x(before) > 12:  # shorter ones lie under the dot
                box(ax, x(before), y - 5, x(value) - x(before), 10, colour, radius=2, z=3)
            dot(ax, x(value), y, colour, t.card)
            end = beside(ax, t, x(value) + 15, y, f"+{gain:.3f}", t.card)
            if chance:
                beside(ax, t, end + 9, y, f"seeds alone differ by {spread(name, 'beam5'):.3f}", t.card, 15, "regular", t.soft)

    save("steps", 540, paint)


def parts() -> None:
    """Left: every recurrent cell with every attention. Right: every encoder with the same decoder."""
    score = cider()
    cells, looks = {"rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU"}, {"none": "No attention", "bahdanau": "Bahdanau", "luong": "Luong"}
    name = lambda cell, look: "k2_recipe_30k" if (cell, look) == ("lstm", "bahdanau") else f"m_convnext_{cell}_{look}"  # noqa: E731
    table = {(c, a): score[name(c, a), "beam5"] for c in cells for a in looks}
    low, high = min(table.values()), max(table.values())
    encoders = {"m_resnet_lstm_bahdanau": "ResNet50", "m_inception_lstm_bahdanau": "InceptionV3", "m_efficientnet_lstm_bahdanau": "EfficientNetV2-L",
                "k2_recipe_30k": "ConvNeXt-B", "m_convnext_large_lstm_bahdanau": "ConvNeXt-L"}
    photos = config("k2_recipe_30k")["train_images"]
    middle, top = 545, 82

    def paint(ax, t):
        heading(ax, t, "Which decoder?", "Test CIDEr with the ConvNeXt-B encoder")
        heading(ax, t, "Which encoder?", "Test CIDEr with LSTM and Bahdanau attention", middle)
        for j, look in enumerate(looks):
            words(ax, 112 + 124 * j + 60, top + 10, looks[look], 16, "medium", theme=t, ha="center")
        for i, cell in enumerate(cells):
            y = top + 30 + 72 * i
            words(ax, LEFT, y + 34, cells[cell], 17, "medium", theme=t)
            for j, look in enumerate(looks):
                value = table[cell, look]
                fill = t.tint(t.blue, 0.12 + (0.76 if t.name == "light" else 0.66) * (value - low) / (high - low))
                box(ax, 112 + 124 * j, y, 120, 68, fill, radius=6)
                words(ax, 112 + 124 * j + 60, y + 34, f"{value:.3f}", 19, "bold", color=on(fill), ha="center")
        x = scale(0, 1.1, middle + 186, 930)
        for i, (run, label) in enumerate(encoders.items()):
            y, value = top + 20 + 48 * i, score[run, "beam5"]
            size, side, _ = GRIDS[config(run)["encoder"]]
            words(ax, middle, y - 10, label, 17, "medium", theme=t)
            words(ax, middle, y + 11, f"{size} px, {side} × {side} regions", 15, color=t.soft)
            box(ax, x(0), y - 9, x(value) - x(0), 18, t.blue if run == "k2_recipe_30k" else t.faint, radius=4)
            box(ax, x(0), y - 9, 6, 18, t.blue if run == "k2_recipe_30k" else t.faint, radius=0)
            words(ax, x(value) + 9, y, f"{value:.3f}", 17, "medium", theme=t)
        words(ax, LEFT, top + 268, f"All trained on {photos:,} photos with the same recipe and scored with 5 beams. ConvNeXt-B with LSTM and Bahdanau is the average of "
             "three seeds.", 15, color=t.soft)

    save("parts", top + 286, paint)


def training() -> None:
    """Validation CIDEr after every epoch: the classic model, and the final one through both of its objectives."""
    ours, scst, classic = (history(e) for e in ("f1_strong_full", "f2_strong_full_scst", "s0_classic"))
    switch = ours[0][-1]
    assert abs(scst[1][0] - ours[1][-1]) < 1e-9 and scst[0][0] == 0  # fine-tuning starts from the last epoch of the first stage
    final = ours[0] + [switch + e for e in scst[0][1:]], ours[1] + scst[1][1:]
    last, few = final[0][-1], config("s0_classic")["train_images"]
    x, y = scale(0, last, 46, 850), scale(0.2, 1.4, 396, 88)

    def paint(ax, t):
        heading(ax, t, "Validation CIDEr during training", f"Greedy search. One epoch is {ALL_PHOTOS:,} photos for the final model and {few:,} for the classic one (average of three seeds).")
        for tick in np.arange(0.2, 1.45, 0.2):
            rule(ax, t, x(0), y(tick), x(last), y(tick))
            words(ax, x(0) - 10, y(tick), f"{tick:.1f}", 15, color=t.soft, ha="right")
        for epoch in range(0, last + 1, 5):
            words(ax, x(epoch), y(0.2) + 20, f"{epoch}" if epoch else "epoch 0", 15, color=t.soft, ha="center" if epoch else "left")
        ax.plot([x(switch)] * 2, [y(1.4), y(0.86)], color=t.soft, linewidth=1.08, linestyle=(0, (6, 4)), zorder=2)
        words(ax, x(switch) - 12, y(0.9), "cross-entropy", 16, "medium", theme=t, ha="right")
        words(ax, x(switch) + 12, y(0.9), "CIDEr fine-tuning, the reward is the metric itself", 16, "medium", theme=t)
        for (epochs, scores), colour, title in ((classic, t.soft, "Classic model"), (final, t.blue, "Final model")):
            ax.plot([x(e) for e in epochs], [y(s) for s in scores], color=colour, linewidth=1.8, zorder=4, solid_joinstyle="round", solid_capstyle="round")
            dot(ax, x(epochs[-1]), y(scores[-1]), colour, t.page, 5)
            if epochs[-1] == last:  # next to the grid
                words(ax, x(last) + 14, y(scores[-1]) - 10, title, 17, "medium", theme=t)
                words(ax, x(last) + 14, y(scores[-1]) + 12, f"{scores[-1]:.3f}", 16, color=t.soft)
            else:  # between two lines of the grid
                words(ax, x(epochs[-1]) + 14, y(scores[-1]) + 16, title, 17, "medium", theme=t)
                words(ax, x(epochs[-1]) + 22 + width_of(title, 17, "medium"), y(scores[-1]) + 16, f"{scores[-1]:.3f}", 16, color=t.soft)
        dot(ax, x(switch), y(ours[1][-1]), t.blue, t.page, 5)
        words(ax, x(switch) + 12, y(ours[1][-1]) + 18, f"{ours[1][-1]:.3f}", 16, color=t.soft)

    save("training", 432, paint)


def gpus() -> None:
    """Both GPUs of one Kaggle session, minute by minute."""
    with open(RESULTS / "gpu_session.csv") as f:
        rows = list(csv.DictReader(f))
    clock = lambda s: datetime.strptime(s, "%H:%M:%S")  # noqa: E731
    begin = min(clock(r["start"]) for r in rows)
    for r in rows:
        r["from"], r["to"] = ((clock(r[k]) - begin).total_seconds() / 60 for k in ("start", "end"))
    end, work = max(r["to"] for r in rows), sum(r["to"] - r["from"] for r in rows)
    shared = {(r["start"], r["what"]) for r in rows if r["gpu"] == "0"} & {(r["start"], r["what"]) for r in rows if r["gpu"] == "1"}
    x = scale(0, end, 78, RIGHT)

    def paint(ax, t):
        heading(ax, t, "One Kaggle session, two GPUs", f"{work:.0f} minutes of GPU work in {end:.0f} minutes. While one GPU trains, the other prepares the next model and trains it.")
        block = lambda colour: lambda a, b: box(ax, a - 7, b - 7, 14, 14, colour, radius=3)  # noqa: E731
        legend(ax, t, [("image features", block(t.faint)), ("training", block(t.blue))])
        rule(ax, t, x(0), 246, x(end), 246)
        for tick in range(0, int(end) + 1, 10):
            rule(ax, t, x(tick), 246, x(tick), 252)
            words(ax, x(tick), 265, f"{tick} min", 15, color=t.soft, ha="center" if tick else "left")
        for gpu, y in (("0", 130), ("1", 208)):
            mine = [r for r in rows if r["gpu"] == gpu]
            words(ax, LEFT, y, f"GPU {gpu}", 17, "medium", theme=t)
            for before, r in zip([None, *mine], mine):
                training = r["kind"] == "training"
                fill, width = t.blue if training else t.faint, x(r["to"]) - x(r["from"]) - 2
                box(ax, x(r["from"]), y - 12, width, 24, fill, radius=4, z=3)
                label = f"{r['to'] - r['from']:.0f} min"
                assert width_of(label, 15, "medium") + 8 < width
                words(ax, x(r["from"]) + width / 2, y, label, 15, "medium", color=on(fill), ha="center", zorder=4)
                if training:  # its name stands above, from where its features begin
                    words(ax, x(before["from"]), y - 26, r["what"].removeprefix("k5: ").replace("two", "ConvNeXt-B, two"), 15, theme=t)
            if gpu == "1" and (mine[0]["start"], mine[0]["what"]) in shared:
                words(ax, x(mine[0]["from"]), y + 26, "shared with GPU 0", 15, color=t.soft)
            if mine[-1]["to"] < end - 5:
                words(ax, x(mine[-1]["to"]) + 12, y, "nothing left in the queue", 15, color=t.soft)

    save("gpus", 280, paint)


def search() -> None:
    """Greedy against beam search, before and after fine-tuning on CIDEr."""
    score = cider()
    rows = [("s0_classic", "Classic model", "trained with cross-entropy"), ("f1_strong_full", "Final model, first stage", "trained with cross-entropy"),
            ("f2_strong_full_scst", "Final model", "then fine-tuned on CIDEr")]
    x = scale(0.7, 1.4, 290, 940)

    def paint(ax, t):
        heading(ax, t, "What beam search adds", "Test CIDEr of the same model with both searches")
        greedily = lambda a, b: box(ax, a - 1.5, b - 11, 3, 22, t.soft, radius=1.5, z=6)  # noqa: E731
        legend(ax, t, [("greedy", greedily), ("5 beams", lambda a, b: dot(ax, a, b, t.blue, t.page))])
        for tick in np.arange(0.7, 1.45, 0.1):
            rule(ax, t, x(tick), 86, x(tick), 270)
            words(ax, x(tick), 288, f"{tick:.1f}", 15, color=t.soft, ha="center")
        for i, (run, title, detail) in enumerate(rows):
            y, greedy, beam = 118 + 62 * i, score[run, "greedy"], score[run, "beam5"]
            words(ax, LEFT, y - 11, title, 17, "medium", theme=t)
            words(ax, LEFT, y + 12, detail, 15, color=t.soft)
            box(ax, x(greedy), y - 2, x(beam) - x(greedy), 4, t.blue, radius=0, z=3)
            dot(ax, x(beam), y, t.blue, t.page)
            greedily(x(greedy), y)
            beside(ax, t, x(beam) + 16, y, f"+{beam - greedy:.3f}", t.page)

    save("search", 306, paint)


ALL = {"steps": steps, "parts": parts, "training": training, "gpus": gpus, "search": search}
