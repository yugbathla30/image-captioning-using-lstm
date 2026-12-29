"""Failure analysis: which kinds of mistakes appear, how often, and the worst examples.

The labels are simple word-list rules. They point to likely problems and are no substitute for
looking at the photos, which is why every label comes with examples.
"""
from __future__ import annotations

from collections import Counter

from .text import tokenize

COLOURS = set("red blue green yellow orange purple pink brown black white gray grey silver gold tan beige".split())
COUNTS = {"one": 1, "two": 2, "couple": 2, "pair": 2, "three": 3, "four": 4, "five": 5, "six": 6}
MINOR = set("""a an the of with in on at to and or for by from is are was were be being it its his her their there this
that some very up down out over under near next top front back side while as has have holding sitting standing
looking 's into onto off through around behind above below between together other""".split()) | COLOURS | set(COUNTS)

LABELS = {
    "nothing_shared": "No main word in common with any reference",
    "missed_subject": "Leaves out a word that at least 3 references use",
    "wrong_colour": "Names a colour that no reference names, while they name another",
    "wrong_count": "Gives a number that no reference gives, while they give another",
    "repeats": "Says the same main word twice",
    "cut_off": "Ends in the middle of a phrase",
}


def label_caption(words: list[str], references: list[str]) -> list[str]:
    refs = [tokenize(r) for r in references]
    main = [w for w in words if w not in MINOR]
    said_by = Counter(w for r in refs for w in set(r) if w not in MINOR)
    labels = []
    if not any(w in said_by for w in main):
        labels.append("nothing_shared")
    if any(n >= 3 and w not in words for w, n in said_by.items()):
        labels.append("missed_subject")
    for name, group in (("wrong_colour", {c: c for c in COLOURS}), ("wrong_count", COUNTS)):
        mine = {group[w] for w in words if w in group}
        theirs = {group[w] for r in refs for w in r if w in group}
        if mine and theirs and not mine & theirs:
            labels.append(name)
    if any(n > 1 for n in Counter(main).values()):
        labels.append("repeats")
    if words and words[-1] in {"a", "an", "the", "of", "with", "in", "on", "at", "to", "and", "for", "by"}:
        labels.append("cut_off")
    return labels


def analyse(captions: dict[int, list[str]], references: dict[int, list[str]],
            cider: dict[int, float], examples: int = 3) -> dict:
    labels = {i: label_caption(w, references[i]) for i, w in captions.items()}
    counts = Counter(name for found in labels.values() for name in found)
    worst_first = sorted(captions, key=lambda i: cider[i])
    distinct = len({tuple(w) for w in captions.values()})
    return {
        "images": len(captions),
        "distinct_captions": distinct,
        "mean_words": round(sum(map(len, captions.values())) / len(captions), 2),
        "unlabelled": sum(not v for v in labels.values()),
        "labels": {name: {"meaning": LABELS[name], "images": counts[name],
                          "share": round(counts[name] / len(captions), 4),
                          "examples": [i for i in worst_first if name in labels[i]][:examples]} for name in LABELS},
        "worst": worst_first[:examples * 4],
        "best": worst_first[::-1][:examples * 2],
    }


def to_markdown(run: str, result: dict, captions: dict[int, list[str]], references: dict[int, list[str]],
                cider: dict[int, float]) -> str:
    lines = [f"# Failure analysis: {run}", "",
             f"{result['images']} images, {result['distinct_captions']} distinct captions, "
             f"{result['mean_words']} words on average. {result['unlabelled']} captions got no label.", "",
             "Labels are word-list rules, so treat the shares as approximate. One caption can have several.", "",
             "| Label | Meaning | Images | Share |", "|---|---|---|---|"]
    for name, row in sorted(result["labels"].items(), key=lambda kv: -kv[1]["images"]):
        lines.append(f"| {name} | {row['meaning']} | {row['images']} | {100 * row['share']:.1f}% |")
    shown = [(f"Examples: {n}", r["examples"]) for n, r in result["labels"].items() if r["examples"]]
    for title, ids in [("Lowest CIDEr", result["worst"]), *shown, ("Highest CIDEr", result["best"])]:
        lines += ["", f"## {title}", ""]
        for i in ids:
            lines += [f"- **{i}** (CIDEr {cider[i]:.2f}): {' '.join(captions[i])}",
                      *(f"    - ref: {r}" for r in references[i][:3])]
    return "\n".join(lines) + "\n"
