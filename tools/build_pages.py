"""Add the text pages to the demo page: what search engines read, the explanation, and the sitemap.

    python tools/build_pages.py docs
"""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PAGES = Path(__file__).resolve().parent / "pages"
ADDRESS = "https://yugbathla30.github.io/image-captioning-using-lstm/"
TITLE = "Image captioning demo: LSTM, GRU and attention compared"
DESCRIPTION = "Pick a photo and see how 22 image captioning models describe it: CNN encoders with RNN, LSTM and GRU decoders, with and without attention."


def main(out: Path) -> None:
    images = out / "images"
    images.mkdir(exist_ok=True)
    shutil.copy(PAGES / "social-preview.png", images)
    guide = (PAGES / "how-it-works.html").read_text()
    for name in ("attention", "model"):
        for mode in ("light", "dark"):
            shutil.copy(ROOT / "figures" / f"{name}-{mode}.webp", images)
        width, height = Image.open(images / f"{name}-light.webp").size
        guide = guide.replace(f"WH{name}", f'width="{width}" height="{height}"')
    font = next((out / "assets").glob("figtree-latin-wght-normal-*.woff2")).name
    guide = guide.replace("FONT", font).replace("CODE", html.escape((PAGES / "attention.py").read_text().strip(), quote=False))
    (out / "how-it-works").mkdir(exist_ok=True)
    (out / "how-it-works" / "index.html").write_text(guide)

    page = (out / "index.html").read_text()
    if 'rel="canonical"' not in page:
        page = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", page)
        page = re.sub(r'(<meta name="description" content=").*?"', rf'\g<1>{DESCRIPTION}"', page)
        page = page.replace("  </head>", (PAGES / "head.html").read_text() + "  </head>")
        page = re.sub(r"    <noscript>.*?</noscript>\n", lambda m: (PAGES / "below.html").read_text() + m.group(0), page)
        (out / "index.html").write_text(page)
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     f"  <url><loc>{ADDRESS}</loc></url>\n  <url><loc>{ADDRESS}how-it-works/</loc></url>\n</urlset>\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
