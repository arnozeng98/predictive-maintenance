"""Render a .drawio file to PNG without the draw.io desktop app.

Step 1 writes an HTML page that renders the diagram with the official draw.io viewer:
    python tools/render_drawio.py html docs/architecture/architecture.drawio build/render.html
Step 2: open the page in a (headless) browser, move the rendered <svg> to <body>, scroll over it and
save viewport screenshots as t_<scrollX>_<scrollY>.png into one folder.
Step 3 stitches the tiles:
    python tools/render_drawio.py stitch build/tiles docs/architecture/architecture.png --width 1960 --height 1130 \
        --viewport 770x462 --scale 1.25

Exporting from draw.io (File > Export as > PNG) gives the same result when the desktop app is available.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path


def write_html(drawio: Path, out: Path) -> None:
    cfg = json.dumps({"highlight": "#0000ff", "nav": False, "resize": False, "toolbar": "", "lightbox": False,
                      "xml": drawio.read_text(encoding="utf-8")})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        '<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;background:#fff}</style></head><body>'
        f'<div class="mxgraph" id="d" style="max-width:none;" data-mxgraph="{html.escape(cfg, quote=True)}"></div>'
        '<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script></body></html>',
        encoding="utf-8",
    )


def stitch(tiles: Path, out: Path, width: int, height: int, viewport: tuple[int, int], scale: float) -> None:
    from PIL import Image

    canvas = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    for f in sorted(tiles.glob("t_*.png")):
        x, y = map(float, re.findall(r"t_([\d.]+)_([\d.]+)\.png", f.name)[0])
        tile = Image.open(f).convert("RGB").crop((0, 0, round(viewport[0] * scale), round(viewport[1] * scale)))
        canvas.paste(tile, (round(x * scale), round(y * scale)))
    canvas.save(out, optimize=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("html")
    h.add_argument("drawio", type=Path)
    h.add_argument("out", type=Path)
    s = sub.add_parser("stitch")
    s.add_argument("tiles", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--width", type=int, required=True)
    s.add_argument("--height", type=int, required=True)
    s.add_argument("--viewport", default="770x462")
    s.add_argument("--scale", type=float, default=1.25)
    a = p.parse_args()
    if a.cmd == "html":
        write_html(a.drawio, a.out)
    else:
        vw, vh = map(int, a.viewport.split("x"))
        stitch(a.tiles, a.out, a.width, a.height, (vw, vh), a.scale)


if __name__ == "__main__":
    main()
