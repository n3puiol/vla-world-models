#!/usr/bin/env python3
"""Build step for the project page.

Two jobs, both cheap enough to run on every push:

1. Render the LaTeX figure PDFs in ``static/images`` to the PNGs that
   ``index.html`` actually loads, so the page never drifts from the figures.
2. Check that every local ``src``/``href`` in ``index.html`` resolves to a file
   that exists, so a renamed video or image fails the build instead of turning
   into a broken tile on the live site.

Run it from anywhere: ``python website/build.py``.
"""

import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent

# figure stem -> render width in pixels
FIGURES = {
    "overall_architecture": 2400,
    "dit_architecture": 2000,
}


def render_figures() -> None:
    import pymupdf

    for stem, width in FIGURES.items():
        pdf = SITE / "static" / "images" / f"{stem}.pdf"
        png = pdf.with_suffix(".png")
        if not pdf.exists():
            sys.exit(f"missing figure source: {pdf.relative_to(SITE)}")

        page = pymupdf.open(pdf)[0]
        zoom = width / page.rect.width
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        pixmap.save(png)
        print(f"rendered {png.relative_to(SITE)} ({pixmap.width}x{pixmap.height})")


def check_references() -> None:
    html = (SITE / "index.html").read_text()
    references = re.findall(r'(?:src|href)="(\./static/[^"]+)"', html)

    missing = sorted({ref for ref in references if not (SITE / ref).exists()})
    for ref in missing:
        print(f"missing asset: {ref}", file=sys.stderr)
    if missing:
        sys.exit(f"{len(missing)} referenced asset(s) not found")

    print(f"checked {len(set(references))} local asset references, all present")


if __name__ == "__main__":
    render_figures()
    check_references()
