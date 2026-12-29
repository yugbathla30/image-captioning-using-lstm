"""The shared look of the README's figures: one font, one palette, a light and a dark version of each.

Positions and sizes are pixels from the top left corner, as in a drawing program.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as Outline
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "figures"
WIDTH = 1000  # GitHub shows a README about 850 pixels wide
FONTS = {"regular": "Figtree", "medium": "Figtree Medium", "bold": "Figtree SemiBold"}

for file in (Path(__file__).parent / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(file)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # it reports every weight that a font file does not have
plt.rcParams.update({"font.family": ["Figtree", "DejaVu Sans"], "svg.fonttype": "path", "svg.hashsalt": "figures", "axes.unicode_minus": True})


@dataclass(frozen=True)
class Theme:
    name: str
    page: str    # the background of the README itself
    card: str    # a quiet area on the page
    raised: str  # something that lies on a card
    line: str
    ink: str
    soft: str    # secondary text
    faint: str   # marks that are only context
    # Checked for colour blindness, all pairs, on both backgrounds. Text never uses them.
    blue: str
    orange: str
    aqua: str

    def tint(self, colour: str, strength: float = 0.14) -> tuple:
        """The colour as a light area on the page."""
        a, b = (np.array(matplotlib.colors.to_rgb(c)) for c in (self.page, colour))
        return tuple(a + (b - a) * strength)


LIGHT = Theme("light", "#ffffff", "#f3f4f6", "#ffffff", "#d1d5db", "#1f2328", "#59636e", "#b3b9c0", "#257de0", "#f47230", "#00b894")
DARK = Theme("dark", "#0d1117", "#161b22", "#21262d", "#363d46", "#e9eef4", "#9aa4ae", "#565f69", "#338ced", "#e76624", "#00a888")


def canvas(width: float, height: float, theme: Theme):
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=theme.page)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def save(name: str, height: float, paint, width: float = WIDTH, photos: bool = False) -> None:
    """Call `paint(ax, theme)` for both versions. Figures with photos become WebP, the others SVG."""
    OUT.mkdir(exist_ok=True)
    for theme in (LIGHT, DARK):
        fig, ax = canvas(width, height, theme)
        paint(ax, theme)
        path = OUT / f"{name}-{theme.name}.{'webp' if photos else 'svg'}"
        fig.savefig(path, facecolor=theme.page, **({"dpi": 200, "pil_kwargs": {"quality": 90, "method": 6}} if photos else {"metadata": {"Date": None}}))
        plt.close(fig)
        print(path.relative_to(ROOT), f"{path.stat().st_size / 1024:.0f} KB")


def text(ax, x, y, words, size=17, weight="regular", color=None, theme=None, ha="left", va="center", spacing=1.35, **more):
    """`va="center"` centres on the letters' height. `size` is in pixels."""
    return ax.text(x, y, words, fontsize=size * 0.72, family=[FONTS[weight], "DejaVu Sans"], color=color or theme.ink, ha=ha,
                   va="center_baseline" if va == "center" and "\n" not in words else va, linespacing=spacing, **more)


def width_of(words: str, size=17, weight="regular") -> float:
    """How many pixels a line of text takes."""
    prop = font_manager.FontProperties(family=[FONTS[weight]], size=size)
    return TextPath((0, 0), words, prop=prop).get_extents().width if words.strip() else 0.0


def box(ax, x, y, w, h, fill, edge=None, radius=10, width=1.5, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=fill, edgecolor=edge or "none",
                                linewidth=width * 0.72 if edge else 0, zorder=z))


def arrow(ax, points, color, width=2.0, radius=10, head=9, z=2):
    """A line through the points with round corners and a head at the end. Two points make a straight arrow."""
    p = [np.array(q, float) for q in points]
    direction = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2])
    tip, p[-1] = p[-1], p[-1] - direction * head * 0.9
    verts, codes = [p[0]], [Outline.MOVETO]
    for before, corner, after in zip(p, p[1:], p[2:]):
        r = min(radius, np.linalg.norm(corner - before) / 2, np.linalg.norm(after - corner) / 2)
        verts += [corner - (corner - before) / np.linalg.norm(corner - before) * r, corner, corner + (after - corner) / np.linalg.norm(after - corner) * r]
        codes += [Outline.LINETO, Outline.CURVE3, Outline.CURVE3]
    ax.add_patch(PathPatch(Outline([*verts, p[-1]], [*codes, Outline.LINETO]), facecolor="none", edgecolor=color, linewidth=width * 0.72, zorder=z, capstyle="round"))
    side = np.array([-direction[1], direction[0]])
    ax.add_patch(Polygon([tip, tip - direction * head + side * head * 0.55, tip - direction * head - side * head * 0.55], closed=True, facecolor=color, edgecolor="none", zorder=z))


def picture(ax, pixels, x, y, w, h, radius=8, z=2, **how):
    """A photo or a heatmap with round corners."""
    shown = ax.imshow(pixels, extent=(x, x + w, y + h, y), aspect="auto", zorder=z, **how)
    shape = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(shape)
    shown.set_clip_path(shape)
    ax.set_xlim(0, ax.figure.get_figwidth() * 100)
    ax.set_ylim(ax.figure.get_figheight() * 100, 0)
    return shown
