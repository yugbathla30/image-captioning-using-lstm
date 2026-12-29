"""The README's diagrams. Every caption, weight, probability and score in them is measured.

    python tools/figures/diagrams.py                                             draw
    python tools/figures/diagrams.py path/to/app_models path/to/data/captions    measure again, then draw

`measure` runs the best exported model on four sample photos and keeps the results in figures/data/diagrams.json. The
drawing functions read that file and results/scores.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figures import style  # noqa: E402
from figures.style import OUT, ROOT, Theme, arrow, box, picture, save, width_of  # noqa: E402

SAMPLES, DATA = ROOT / "samples", OUT / "data" / "diagrams.json"
FILES = {s["id"]: SAMPLES / s["file"] for s in json.loads((SAMPLES / "samples.json").read_text())}
MODEL = "f2_strong_full_scst"
SUNSET, CYCLIST, KITTEN, SKATER = "13774", "18783", "25138", "45175"


# Measuring ----------------------------------------------------------------------------------------

def measure(models: Path, captions: Path) -> None:
    sys.path[:0] = [str(ROOT), str(ROOT / "app")]
    from captioning.cider import CiderD
    from captioning.dataset import CaptionData
    from server.inference import BOS, EOS, PAD, prepare, read_photo, search
    from server.models import ModelStore

    store = ModelStore(Path(models))
    decoder, vocab, settings = store.decoder(MODEL), store.vocab, store.settings(MODEL, "beam")
    info = store.model(MODEL)
    size = store.registry["encoders"][info["encoder"]]["input_size"]

    def look(photo: str) -> np.ndarray:
        pixels = prepare(read_photo(FILES[photo].read_bytes()), size)
        return store.encoder(info["encoder"]).run(None, {"photo": pixels})[0]

    # One caption with its attention, and the word probabilities of its last step.
    features = look(SUNSET)
    words, attention = search(decoder, features, vocab, settings)
    memory, state = decoder.start(features, 1)
    for word in [BOS] + [vocab.words.index(w) for w in words[:-1]]:
        logits, _, state = decoder.step(np.array([word]), memory, state)
    chances = np.exp(_log_softmax(_real_words(logits, first=False)))[0]
    best = np.argsort(-chances)[:4]
    grid = features[0] - features[0].mean(0)
    strongest = grid @ np.linalg.svd(grid, full_matrices=False)[2][0]  # what varies most between the regions
    one = {"photo": SUNSET, "words": words, "attention": np.round(attention.astype(float), 4).tolist(),
           "top": [[vocab.words[i], round(float(chances[i]), 5)] for i in best],
           "regions": np.round((strongest - strongest.min()).astype(float) / np.ptp(strongest), 3).tolist()}

    # Five captions drawn as in the CIDEr fine-tuning, each compared with the mean of the other four.
    data = CaptionData.load(Path(captions))
    cut = lambda ids: tuple(int(i) for i in ids if i != PAD)  # noqa: E731
    references = lambda row: [cut(c[1:]) for c in data.table[row, : data.counts[row]]]  # noqa: E731
    scorer = CiderD({row: references(row) for row in data.rows("train")}, cache=False)
    row = int(np.flatnonzero(data.coco_ids == int(CYCLIST))[0])
    scorer._tokens = {row: references(row)}  # the words' rarity stays that of the training captions
    seed, count = 1, 5
    drawn = [cut(ids) for ids in _draw(decoder, look(CYCLIST), count, np.random.default_rng(seed))]
    rewards = np.array(scorer.score_many(row, drawn))
    others = (rewards.sum() - rewards) / (count - 1)
    five = {"photo": CYCLIST, "seed": seed,
            "samples": [{"words": [vocab.words[i] for i in ids if i != EOS], "reward": round(float(r), 4), "gain": round(float(r - o), 4)}
                        for ids, r, o in zip(drawn, rewards, others)]}

    # The partial captions that beam search keeps after every step.
    steps, ends = _beams(decoder, look(KITTEN), vocab, settings)
    three = {"photo": KITTEN, "beam": settings.beam, "length_penalty": settings.length_penalty, "steps": steps, "ends": ends}
    assert ends[0][0] == search(decoder, look(KITTEN), vocab, settings)[0]

    app = {"photo": SKATER, "words": search(decoder, look(SKATER), vocab, settings)[0], "models": len(store.registry["models"])}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps({"model": MODEL, "vocabulary": len(vocab.words), "photos": data.summary["sizes"], "one_caption": one,
                                "five_samples": five, "three_beams": three, "app": app}, separators=(",", ":")))


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _real_words(logits: np.ndarray, first: bool) -> np.ndarray:
    logits[:, [0, 1, 3] + ([2] if first else [])] = -1e9  # padding, begin and unknown; the first word is never the end
    return logits


def _draw(decoder, features, count: int, random) -> np.ndarray:
    """`count` captions from the model's own distribution, as in `captioning.search.roll_out`."""
    memory, state = decoder.start(features, count)
    word, alive, words = np.full(count, 1), np.ones(count, bool), []
    for t in range(21):
        logits, _, state = decoder.step(word, memory, state)
        noise = -np.log(-np.log(random.uniform(1e-7, 1.0, logits.shape)))
        word = np.where(alive, (_real_words(logits, t == 0) + noise).argmax(-1), 0)
        alive &= word != 2
        words.append(word)
    return np.stack(words, 1)


def _beams(decoder, features, vocab, settings):
    """`server.inference.search` for one photo, but it reports the kept captions of every step."""
    k = settings.beam
    memory, state = decoder.start(features, k)
    adjusted = lambda total, n: total / ((5 + n) / 6) ** settings.length_penalty  # noqa: E731
    alive, done, steps = [((), 0.0, 0)], [], []  # words, log-probability, row in the decoder's state
    for t in range(21):
        last = np.full(k, 1)
        for ids, _, r in alive:
            last[r] = ids[-1] if ids else 1
        logits, _, state = decoder.step(last, memory, state)
        logp = _log_softmax(_real_words(logits, t == 0))
        options = [(ids, total, None) for ids, total in done]
        for ids, total, r in alive:
            if ids and vocab.dangling[ids[-1]]:
                logp[r, 2] = -1e9
            if ids:
                logp[r, ids[-1]] = -1e9
            for j in range(len(ids) - 2):
                if ids[j:j + 2] == ids[-2:]:
                    logp[r, ids[j + 2]] = -1e9
            options += [((*ids, int(i)), total + float(logp[r, i]), r) for i in np.argsort(-logp[r])[: k + 1]]
        kept = sorted(options, key=lambda o: -adjusted(o[1], len(o[0])))[:k]
        done = [(ids, total) for ids, total, _ in kept if ids[-1] == 2]
        going = [o for o in kept if o[0][-1] != 2]
        steps.append([[[vocab.words[i] for i in ids if i != 2], round(total, 3)] for ids, total, _ in kept])
        if not going:
            break
        rows = [r for *_, r in going]
        state = {name: x[rows + [0] * (k - len(rows))] for name, x in state.items()}
        alive = [(ids, total, new) for new, (ids, total, _) in enumerate(going)]
    ends = sorted(((ids, adjusted(total, len(ids))) for ids, total in done), key=lambda e: -e[1])
    return steps, [[[vocab.words[i] for i in ids if i != 2], round(score, 3)] for ids, score in ends]


# Drawing ------------------------------------------------------------------------------------------

def measured() -> dict:
    return json.loads(DATA.read_text())


def text(ax, x, y, words, size=17, *more, **options):
    """One line, centred on the height of its capitals, so that short words like "a" stay on the same line as the others."""
    return style.text(ax, x, y + 0.35 * size, words, size, *more, va="baseline", **options)


def photo(name: str, width: int, height: int, light: float = 1.0, trim: float = 0.0) -> np.ndarray:
    """A sample photo at twice the size it is drawn. `light` below 1 darkens it and takes most of its colour."""
    image = Image.open(FILES[name]).convert("RGB")
    edge = (trim * image.width, trim * image.height, (1 - trim) * image.width, (1 - trim) * image.height)
    pixels = np.asarray(image.resize((2 * width, 2 * height), Image.LANCZOS, edge), float) / 255
    if light < 1:
        pixels = light * (0.25 * pixels + 0.75 * pixels.mean(-1, keepdims=True))
    return pixels


def regions(ax, theme: Theme, values, x, y, size, colour, base=None, strength=0.92, height=None):
    """12 x 12 squares on a photo or on the page. The colour is stronger where the value is larger."""
    values = np.asarray(values, float).reshape(12, 12)
    layer = np.empty((12, 12, 4))
    layer[..., :3], layer[..., 3] = to_rgb(colour), strength * values / values.max()
    tall = height or size
    if base is None:
        box(ax, x, y, size, tall, theme.page, radius=8, z=2)
    else:
        picture(ax, base, x, y, size, tall)
    picture(ax, layer, x, y, size, tall, z=3, interpolation="nearest")
    line = dict(color=theme.page, linewidth=0.9) if base is None else dict(color="white", linewidth=0.5, alpha=0.25)
    for part in (i / 12 for i in range(1, 12)):
        ax.plot([x + part * size] * 2, [y, y + tall], zorder=4, **line)
        ax.plot([x, x + size], [y + part * tall] * 2, zorder=4, **line)


def block(ax, theme, x, y, w, h, colour, title, *notes):
    """A part of the network: its name and what it does."""
    box(ax, x, y, w, h, theme.tint(colour, 0.16), colour, radius=12, width=2, z=3)
    top = y + h / 2 - len(notes) * 12
    text(ax, x + w / 2, top, title, 19, "bold", theme=theme, ha="center", zorder=5)
    for i, note in enumerate(notes):
        text(ax, x + w / 2, top + 26 + 23 * i, note, 15.5, color=theme.soft, ha="center", zorder=5)


def on_line(ax, theme, x, y, words, back=None):
    """A label that interrupts a line."""
    w = width_of(words, 15.5) + 16
    box(ax, x - w / 2, y - 11, w, 22, back or theme.page, radius=4, z=4)
    text(ax, x, y, words, 15.5, color=theme.soft, ha="center", zorder=5)


def model() -> None:
    facts = measured()
    one = facts["one_caption"]
    weights, sentence = np.array(one["attention"])[-1], one["words"]

    def paint(ax, t):
        side, top, low = 160, 50, 336
        middle, centre = top + side / 2, low + side / 2
        # Once per photo
        text(ax, 40, 26, "Once per photo", 15.5, "medium", t.soft)
        picture(ax, photo(one["photo"], side, side), 40, top, side, side)
        text(ax, 40 + side / 2, top + side + 22, "384 × 384 pixels", 15.5, color=t.soft, ha="center")
        arrow(ax, [(207, middle), (236, middle)], t.soft)
        for x, wide, tall in ((246, 9, 156), (262, 14, 112), (283, 22, 72), (312, 36, 42)):
            box(ax, x, middle - tall / 2, wide, tall, t.tint(t.blue, 0.25 + 0.65 * (x - 246) / 66), radius=4)
        text(ax, 297, top + side + 22, "ConvNeXt-B", 19, "bold", theme=t, ha="center")
        text(ax, 297, top + side + 45, "pre-trained, frozen", 15.5, color=t.soft, ha="center")
        arrow(ax, [(356, middle), (384, middle)], t.soft)
        for i in (2, 1):
            box(ax, 392 + 6 * i, top - 6 * i, side, side, t.tint(t.blue, 0.42 - 0.12 * i), t.page, radius=8, width=2)
        regions(ax, t, 0.12 + 0.88 * np.array(one["regions"]), 392, top, side, t.blue)
        text(ax, 392 + side / 2, top + side + 22, "144 regions,", 15.5, color=t.soft, ha="center")
        text(ax, 392 + side / 2, top + side + 44, "1,024 numbers each", 15.5, color=t.soft, ha="center")
        # Once per word
        box(ax, 20, 284, 960, 316, t.card, radius=16, z=0)
        text(ax, 40, 308, "Once per word", 15.5, "medium", t.soft)
        arrow(ax, [(392 + side / 2, top + side + 60), (392 + side / 2, low - 8)], t.blue, width=3, head=11)
        arrow(ax, [(430, top + side + 60), (430, 306), (247, 306), (247, centre - 66)], t.blue)
        on_line(ax, t, 336, 306, "their mean", t.card)
        box(ax, 40, centre - 26, 60, 52, t.raised, t.aqua, radius=10, width=2)
        text(ax, 70, centre, sentence[-2], 22, "bold", theme=t, ha="center")
        text(ax, 70, centre - 44, "last word", 15.5, color=t.soft, ha="center")
        arrow(ax, [(106, centre), (142, centre)], t.soft, width=2.4)
        block(ax, t, 150, centre - 58, 194, 116, t.aqua, "Attention LSTM", "decides where to look", "1,024 units")
        arrow(ax, [(350, centre), (384, centre)], t.soft, width=2.4)
        regions(ax, t, weights, 392, low, side, t.orange, photo(one["photo"], side, side, 0.8), strength=0.75)
        text(ax, 392 + side / 2, low + side + 17, "144 weights", 15.5, color=t.soft, ha="center")
        arrow(ax, [(558, centre), (584, centre)], t.soft, width=2.4)
        box(ax, 592, centre - 54, 12, 108, t.blue, radius=5)
        text(ax, 598, centre + 72, "weighted", 15.5, color=t.soft, ha="center")
        text(ax, 598, centre + 92, "sum", 15.5, color=t.soft, ha="center")
        arrow(ax, [(611, centre), (638, centre)], t.soft, width=2.4)
        block(ax, t, 646, centre - 58, 166, 116, t.aqua, "Language LSTM", "decides what to say", "1,024 units")
        arrow(ax, [(818, centre), (846, centre)], t.soft, width=2.4)
        text(ax, 850, centre - 72, f"{facts['vocabulary']:,} entries", 15.5, color=t.soft)
        for i, (word, chance) in enumerate(one["top"]):
            y = centre - 44 + 30 * i
            box(ax, 850, y - 13, 118, 26, t.raised, radius=6)
            box(ax, 850, y - 13, max(3, 118 * chance), 26, t.tint(t.aqua, 0.45), radius=min(6, max(1.5, 59 * chance)))
            text(ax, 858, y, word, 15.5, "bold" if i == 0 else "regular", t.ink if i == 0 else t.soft, zorder=5)
            text(ax, 961, y, f"{100 * chance:.1f}%" if chance > 0.1 else f"{100 * chance:.2f}%", 15.5, color=t.ink if i == 0 else t.soft, ha="right", zorder=5)
        # What goes back
        arrow(ax, [(760, centre + 58), (760, 542), (247, 542), (247, centre + 66)], t.soft, width=1.6)
        on_line(ax, t, 472, 542, "memory of the sentence so far", t.card)
        arrow(ax, [(908, centre + 66), (908, 574), (70, 574), (70, centre + 34)], t.soft, width=1.6)
        on_line(ax, t, 472, 574, "the new word is the next input", t.card)
        # The result
        text(ax, 640, 26, "Caption", 15.5, "medium", t.soft)
        for y, words in ((82, " ".join(sentence[:3])), (120, " ".join(sentence[3:-1]))):
            text(ax, 640, y, words, 27, "medium", theme=t)
        text(ax, 640, 160, sentence[-1], 27, "bold", theme=t)
        ax.plot([640, 640 + width_of(sentence[-1], 27, "bold")], [181, 181], color=t.aqua, linewidth=2.4, solid_capstyle="round")
        arrow(ax, [(908, centre - 88), (908, 162), (748, 162)], t.soft, width=2.4)

    save("model", 620, paint, photos=True)


def attention() -> None:
    one = measured()["one_caption"]
    shown = ["person", "beach", "with", "frisbee"]

    def paint(ax, t):
        size, wide, tall, top = 28, 218, 164, 112
        space = width_of("a a", size) - 2 * width_of("a", size)
        widths = [width_of(w, size, "bold" if w in shown else "regular") for w in one["words"]]
        x = 489 - (sum(widths) + space * (len(widths) - 1)) / 2
        for i, (word, width) in enumerate(zip(one["words"], widths)):
            text(ax, x, 34, word, size, "bold" if word in shown else "regular", t.ink if word in shown else t.soft)
            if word in shown:
                panel = shown.index(word)
                left = 40 + panel * (wide + 16)
                start, end = x + width / 2, left + wide / 2
                ax.plot([x + 2, x + width], [57, 57], color=t.orange, linewidth=2.4, solid_capstyle="round")
                arrow(ax, [(start, 57), (start, 82), (end, 82), (end, top - 6)] if abs(start - end) > 4 else [(start, 57), (start, top - 6)], t.orange)
                regions(ax, t, one["attention"][i], left, top, wide, t.orange, photo(one["photo"], wide, tall, 0.8), 0.75, tall)
            x += width + space

    save("attention", 296, paint, photos=True)


def scst() -> None:
    five = measured()["five_samples"]
    rows = sorted(five["samples"], key=lambda s: -s["reward"])
    furthest = max(abs(r["gain"]) for r in rows)

    def paint(ax, t):
        picture(ax, photo(five["photo"], 200, 164, trim=0.02), 40, 24, 200, 164)
        arrow(ax, [(140, 196), (140, 226)], t.soft, width=2.4)
        block(ax, t, 40, 234, 200, 92, t.aqua, "Decoder", "writes the captions")
        box(ax, 284, 24, 696, 302, t.card, radius=16, z=0)
        arrow(ax, [(247, 280), (278, 280)], t.soft, width=2.4)
        zero = 826
        for x, words, ha in ((308, "Five real samples from the best model", "left"), (712, "CIDEr-D", "right"), (zero, "vs. mean of the other four", "center")):
            text(ax, x, 50, words, 15.5, "medium", t.soft, ha=ha)
        ax.plot([zero, zero], [72, 312], color=t.line, linewidth=1.1, zorder=1)
        for i, row in enumerate(rows):
            y, gain = 94 + 49 * i, row["gain"]
            text(ax, 308, y, " ".join(row["words"]), 17, theme=t)
            text(ax, 712, y, f"{row['reward']:.2f}", 17, "bold", theme=t, ha="right")
            long, colour = 56 * gain / furthest, t.aqua if gain > 0 else t.soft
            box(ax, min(zero, zero + long), y - 9, abs(long), 18, colour, radius=4, z=2)
            box(ax, min(zero, zero + long / 2), y - 9, abs(long / 2), 18, colour, radius=0.01, z=2)  # square at the zero line
            text(ax, zero + long + (8 if gain > 0 else -8), y, f"{gain:+.2f}".replace("-", "\u2212"), 15.5, theme=t, ha="left" if gain > 0 else "right")
            tip = (954, y - 11) if gain > 0 else (954, y + 11)
            arrow(ax, [(954, 2 * y - tip[1]), tip], colour, width=2.6, head=10)
        arrow(ax, [(954, 326), (954, 366), (140, 366), (140, 333)], t.soft, width=2.4)
        on_line(ax, t, 560, 366, "better ones become more likely, worse ones less likely")

    save("scst", 392, paint, photos=True)


def branch(ax, a, b, colour, width, z=1):
    """A smooth line from left to right between two points."""
    bend = min(40, (b[0] - a[0]) * 0.6)
    path = Outline([a, (a[0] + bend, a[1]), (b[0] - bend, b[1]), b], [Outline.MOVETO, *[Outline.CURVE4] * 3])
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=colour, linewidth=0.72 * width, capstyle="round", zorder=z))


def beam() -> None:
    three = measured()["three_beams"]
    ends = [tuple(words) for words, _ in three["ends"]]
    total = {tuple(words): logp for step in three["steps"] for words, logp in step}
    alive = [w for w in total if any(end[: len(w)] == w for end in ends)]
    lost = [w for w in total if w not in alive and w[:1] == alive[0]]  # not shown: "an" and "cat" as first words, given up at once
    rows = {ends[2]: 86, ends[0]: 196, ends[1]: 288}
    steps = max(map(len, ends))
    lane = lambda w: next((y for end, y in sorted(rows.items(), key=lambda r: ends.index(r[0])) if end[: len(w)] == w), 372)  # noqa: E731
    wide = [max([44] + [width_of(w[i], 17, "medium") + 20 for w in (*alive, *lost) if len(w) == i + 1]) for i in range(steps)]
    gap = (920 - sum(wide)) / (steps - 1)
    centre = [40 + sum(wide[:i]) + gap * i + wide[i] / 2 for i in range(steps)]

    def paint(ax, t):
        picture(ax, photo(three["photo"], 172, 114), 40, 20, 172, 114)
        for w in sorted((*alive, *lost), key=len):
            i, y, kept, best = len(w) - 1, lane(w), w in alive, ends[0][: len(w)] == w
            half = (width_of(w[-1], 17, "medium") + 20) / 2
            if i:
                before = (width_of(w[-2], 17, "medium") + 20) / 2
                branch(ax, (centre[i - 1] + before, lane(w[:-1])), (centre[i] - half, y), t.aqua if kept else t.faint, 3.6 if best else 2, z=1)
            box(ax, centre[i] - half, y - 17, 2 * half, 34, t.tint(t.aqua, 0.4) if best else t.tint(t.aqua, 0.13) if kept else t.card, radius=8, z=2)
            text(ax, centre[i], y, w[-1], 17, "medium", t.ink if kept else t.soft, ha="center")
            text(ax, centre[i], y + 30, f"{total[w]:.2f}".replace("-", "\u2212") if i else "", 15, color=t.soft, ha="center")
        x, y = centre[len(lost[-1]) - 1] + 40, lane(lost[-1])
        text(ax, x, y, "dropped after three words", 15.5, color=t.soft)
        text(ax, 960, y, "numbers: log-probability of the caption so far", 15.5, color=t.soft, ha="right")
        x, y = centre[len(ends[0]) - 1] + wide[len(ends[0]) - 1] / 2, lane(ends[0])
        text(ax, x + 14, y, "chosen", 17, "bold", theme=t)

    save("beam", 420, paint, photos=True)


def pipeline() -> None:
    facts = measured()
    one, photos = facts["one_caption"], facts["photos"]
    runs = sorted((ROOT / "results" / "scores").iterdir())
    encoders = {yaml.safe_load((run / "config.yaml").read_text())["encoder"] for run in runs}
    curve = [(e["epoch"], e["val_cider"]) for e in json.loads((ROOT / "results/scores/s1_full_data/history.json").read_text()) if e["epoch"]]
    final = json.loads((ROOT / f"results/scores/{MODEL}/test_tuned.json").read_text())["scores"]["CIDEr"]
    parts = [("Photos", f"{sum(photos.values()):,} from COCO", "Karpathy split", "384 px TFRecords"),
             ("Features", f"from {len(encoders)} encoders,", "stored once for", "many experiments"),
             ("Experiments", f"{len(runs)} in one queue", "one per GPU", "resume after a stop"),
             ("Validation", f"{photos['val']:,} photos choose", "the epoch and the", "search settings"),
             ("Test", f"{photos['test']:,} other photos", "scored at the end", "(COCO scorer)"),
             ("Web app", f"{facts['app']['models']} models as ONNX,", "run on an ordinary", "processor")]
    wide, tall, top = 124, 100, 44
    middle = [40 + wide / 2 + i * (920 - wide) / 5 for i in range(6)]

    def paint(ax, t):
        for i, (x, (title, *notes)) in enumerate(zip(middle, parts)):
            box(ax, x - wide / 2, top, wide, tall, t.card, radius=14, z=0)
            text(ax, x, top + tall + 26, title, 19, "bold", theme=t, ha="center")
            for k, note in enumerate(notes):
                text(ax, x, top + tall + 52 + 22 * k, note, 15.5, color=t.soft, ha="center")
            if i:
                arrow(ax, [(middle[i - 1] + wide / 2 + 6, top + tall / 2), (x - wide / 2 - 5, top + tall / 2)], t.soft, width=2.4)
        # Photos, features, the queue
        for name, dx, dy in (("5278", -20, -14), ("16193", 0, 0), (KITTEN, 20, 14)):
            box(ax, middle[0] + dx - 34, top + 50 + dy - 25, 68, 50, t.card, radius=7, z=2)
            picture(ax, photo(name, 64, 46), middle[0] + dx - 32, top + 50 + dy - 23, 64, 46, radius=5)
        for i in (2, 1):
            box(ax, middle[1] - 37 + 5 * i, top + 17 - 5 * i, 70, 70, t.tint(t.blue, 0.42 - 0.12 * i), t.card, radius=6, width=2)
        regions(ax, t, 0.12 + 0.88 * np.array(one["regions"]), middle[1] - 37, top + 19, 68, t.blue)
        for i in range(len(runs)):
            box(ax, middle[2] - 52 + 15 * (i % 7), top + 21 + 15 * (i // 7), 13, 13, t.aqua if i in (9, 10) else t.tint(t.aqua, 0.5 if i < 9 else 0.2), radius=3)
        # A real validation curve with its best epoch, the final score, the app
        place = lambda e, c: (middle[3] - 46 + 92 * (e - 1) / (len(curve) - 1), top + 80 - 60 * (c - curve[0][1]) / (max(c for _, c in curve) - curve[0][1]))  # noqa: E731
        ax.plot(*zip(*(place(*e) for e in curve)), color=t.aqua, linewidth=1.9, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        best = place(*max(curve, key=lambda e: e[1]))
        ax.plot(*best, "o", color=t.ink, markersize=6.8, markeredgecolor=t.card, markeredgewidth=1.6, zorder=3)
        text(ax, middle[4], top + 42, f"{final:.3f}", 31, "bold", theme=t, ha="center")
        text(ax, middle[4], top + 71, "CIDEr", 15.5, color=t.soft, ha="center")
        x = middle[5] - 48
        box(ax, x, top + 14, 96, 74, t.raised, t.line, radius=7)
        for k in range(3):
            ax.plot(x + 9 + 7 * k, top + 21.5, "o", color=t.faint, markersize=2.6, markeredgewidth=0, zorder=3)
        picture(ax, photo(one["photo"], 56, 40), x + 8, top + 30, 56, 40, radius=3)
        box(ax, x + 8, top + 76, 42, 5, t.aqua, radius=2.4, z=2)
        for k, w in enumerate((18, 14, 18, 11)):
            box(ax, x + 70, top + 32 + 10 * k, w, 5, t.line, radius=2.4, z=2)
        # What validation decides, and the photos that never decide anything
        arrow(ax, [(middle[3], top - 5), (middle[3], 18), (middle[2], 18), (middle[2], top - 6)], t.soft)
        on_line(ax, t, (middle[2] + middle[3]) / 2, 18, "stop early")
        low = top + tall + 116
        arrow(ax, [(middle[0], low), (middle[0], low + 30), (middle[4], low + 30), (middle[4], low)], t.soft)
        on_line(ax, t, (middle[0] + middle[4]) / 2, low + 30, "no setting is chosen with test photos")

    save("pipeline", 308, paint, photos=True)


def app() -> None:
    shown = measured()["app"]
    samples = json.loads((SAMPLES / "samples.json").read_text())
    half = len(shown["words"]) // 2

    def paint(ax, t):
        box(ax, 20, 16, 960, 296, t.card, radius=16, z=0)
        text(ax, 44, 44, "On your own computer", 19, "bold", theme=t)
        text(ax, 44 + width_of("On your own computer", 19, "bold") + 14, 45, "your photos never leave it", 15.5, color=t.soft)
        # The page
        box(ax, 44, 74, 224, 214, t.raised, t.line, radius=10)
        for k in range(3):
            ax.plot(58 + 10 * k, 87, "o", color=t.faint, markersize=3.6, markeredgewidth=0, zorder=3)
        text(ax, 258, 87, "React", 15, color=t.soft, ha="right")
        picture(ax, photo(shown["photo"], 204, 134), 54, 98, 204, 134)
        text(ax, 54, 249, " ".join(shown["words"][:half]), 15.5, "medium", theme=t)
        text(ax, 54, 270, " ".join(shown["words"][half:]), 15.5, "medium", theme=t)
        arrow(ax, [(276, 150), (376, 150)], t.soft, width=2.4)
        text(ax, 324, 132, "photo", 15.5, color=t.soft, ha="center")
        arrow(ax, [(376, 206), (276, 206)], t.soft, width=2.4)
        text(ax, 324, 226, "words and", 15.5, color=t.soft, ha="center")
        text(ax, 324, 246, "attention", 15.5, color=t.soft, ha="center")
        # The server
        box(ax, 386, 74, 574, 214, t.raised, t.line, radius=10)
        text(ax, 406, 100, "FastAPI", 17, "bold", theme=t)
        text(ax, 406 + width_of("FastAPI", 17, "bold") + 12, 100, "keeps recent results, runs one photo at a time", 15.5, color=t.soft)
        block(ax, t, 406, 128, 168, 92, t.blue, "Encoder", "once per photo")
        arrow(ax, [(581, 174), (614, 174)], t.soft, width=2.4)
        block(ax, t, 622, 128, 168, 92, t.aqua, "Decoder", "one word per step")
        arrow(ax, [(797, 158), (830, 158)], t.soft, width=2.4)
        arrow(ax, [(830, 192), (798, 192)], t.soft, width=2.4)
        text(ax, 842, 164, "beam search", 17, "bold", theme=t)
        text(ax, 842, 188, "in NumPy", 15.5, color=t.soft)
        ax.plot([406, 790], [240, 240], color=t.line, linewidth=1.1)
        text(ax, 598, 260, "ONNX Runtime, files opened on first use", 15.5, color=t.soft, ha="center")
        # The public copy
        box(ax, 20, 328, 960, 142, t.card, radius=16, z=0)
        text(ax, 44, 356, "On the public page", 19, "bold", theme=t)
        text(ax, 44 + width_of("On the public page", 19, "bold") + 14, 357, "static files, no server, no uploads", 15.5, color=t.soft)
        x = 44
        for sample in samples:
            w = round(66 * sample["width"] / sample["height"])
            picture(ax, photo(sample["id"], w, 66), x, 384, w, 66, radius=6)
            x += w + 8
        text(ax, x + 16, 396, f"{len(samples) * shown['models'] * 2} captions", 19, "bold", theme=t)
        text(ax, x + 16, 421, "made in advance", 15.5, color=t.soft)
        text(ax, x + 16, 442, f"with all {shown['models']} models", 15.5, color=t.soft)

    save("app", 486, paint, photos=True)


ALL = {"model": model, "attention": attention, "scst": scst, "beam": beam, "pipeline": pipeline, "app": app}


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(Path(sys.argv[1]), Path(sys.argv[2]))
    for paint_one in ALL.values():
        paint_one()
