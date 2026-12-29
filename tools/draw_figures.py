"""Draw the README's figures from the results in this repository.

    python tools/draw_figures.py                    all of them
    python tools/draw_figures.py steps training     only these

The charts read `results/`. The diagrams with a real photo also need the trained models in app/models.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figures import charts, diagrams  # noqa: E402

FIGURES = {**charts.ALL, **diagrams.ALL}

if __name__ == "__main__":
    if unknown := set(sys.argv[1:]) - set(FIGURES):
        sys.exit(f"There is no figure called {', '.join(sorted(unknown))}. There are: {', '.join(FIGURES)}")
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
