"""Official COCO caption metrics, via `pycocoevalcap` (needs Java)."""
from __future__ import annotations

import io
import shutil
import subprocess
from contextlib import redirect_stdout
from pathlib import Path


def _scorers(spice: bool):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge

    scorers = [(Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]), (Meteor(), "METEOR"),
               (Rouge(), "ROUGE-L"), (Cider(), "CIDEr")]
    if spice:
        from pycocoevalcap.spice.spice import Spice

        scorers.append((Spice(), "SPICE"))
    return scorers


def _check_spice() -> None:
    """SPICE only runs on Java 8, and the server that its parser is downloaded from no longer answers."""
    version = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    if 'version "1.8' not in version:
        raise RuntimeError("SPICE needs Java 8 first on the PATH: apt-get install -y openjdk-8-jre-headless")
    from pycocoevalcap.spice import spice

    parser = Path(spice.__file__).parent / "lib" / "stanford-corenlp-3.6.0.jar"
    if not parser.exists():
        raise RuntimeError(f"Put stanford-corenlp-3.6.0.jar and stanford-corenlp-3.6.0-models.jar into {parser.parent}. "
                           "Both are at https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/")


def official_scores(references: dict[int, list[str]], captions: dict[int, str],
                    spice: bool = False) -> tuple[dict[str, float], dict[int, float]]:
    """Corpus scores, plus CIDEr per image for the failure analysis.

    Scores are fractions: BLEU-4 0.392 and CIDEr 1.333 are what papers print as 39.2 and 133.3.
    """
    if not shutil.which("java"):
        raise RuntimeError("The official COCO metrics need Java: apt-get install -y default-jre-headless")
    if spice:
        _check_spice()
    if set(references) != set(captions):
        raise ValueError(f"{len(captions)} captions do not cover the split's {len(references)} images exactly")
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    tokenizer = PTBTokenizer()
    ids = sorted(references)
    truth = tokenizer.tokenize({i: [{"caption": c} for c in references[i]] for i in ids})
    guess = tokenizer.tokenize({i: [{"caption": captions[i]}] for i in ids})
    overall, per_image = {}, {}
    for scorer, names in _scorers(spice):
        if names == "SPICE":
            score, each = scorer.compute_score(truth, guess)
        else:
            with redirect_stdout(io.StringIO()):  # BLEU prints its internal counts
                score, each = scorer.compute_score(truth, guess)
        overall.update(zip(names, score) if isinstance(names, list) else [(names, score)])
        if names == "CIDEr":
            per_image = {i: float(s) for i, s in zip(truth, each)}
    return {k: round(float(v), 4) for k, v in overall.items()}, per_image
