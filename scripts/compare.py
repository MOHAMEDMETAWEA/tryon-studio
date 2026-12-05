"""Build the comparison sheets: person, garment, and every engine's output.

    python scripts/compare.py --pairs examples/pairs.json \
        --engines composite,fashn --out docs/benchmark-images/compare

One sheet per pair (the same person and garment through each engine, in a fixed
order, labelled), plus an index grid of all pairs for a quick read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tryon_studio.imageops import load_image

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
LABEL_HEIGHT = 34
GAP = 16
BACKGROUND = (247, 247, 247)
INK = (30, 30, 30)


def _font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _tile(img: Image.Image, height: int) -> Image.Image:
    scale = height / img.height
    return img.resize((max(1, round(img.width * scale)), height), Image.Resampling.LANCZOS)


def sheet(pair: dict, columns: list[tuple[str, Image.Image]], height: int = 720) -> Image.Image:
    tiles = [(label, _tile(img, height)) for label, img in columns]
    width = sum(t.width for _, t in tiles) + GAP * (len(tiles) - 1)
    canvas = Image.new("RGB", (width, height + LABEL_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = _font()
    x = 0
    for label, tile in tiles:
        canvas.paste(tile, (x, LABEL_HEIGHT))
        draw.text((x + 4, 7), label, fill=INK, font=font)
        x += tile.width + GAP
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="examples/pairs.json")
    parser.add_argument("--engines", default="composite")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bench-root", default="bench")
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    pairs = json.loads(Path(args.pairs).read_text())
    engines = [name.strip() for name in args.engines.split(",") if name.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    made: list[tuple[str, Image.Image]] = []
    for pair in pairs:
        person = load_image(pair["person"])
        garment = load_image(pair["garment"])
        columns: list[tuple[str, Image.Image]] = [("person", person), ("garment", garment)]
        for engine in engines:
            candidate = Path(args.bench_root) / engine / f"{pair['name']}.png"
            if candidate.exists():
                columns.append((engine, load_image(candidate)))
        if len(columns) == 2:
            continue
        image = sheet(pair, columns, args.height)
        image.save(out / f"{pair['name']}.png", optimize=True)
        made.append((pair["name"], image))
        print(f"{pair['name']}: {len(columns) - 2} engine output(s)")

    if made:
        thumbs = []
        for name, image in made:
            thumb = image.copy()
            thumb.thumbnail((900, 900), Image.Resampling.LANCZOS)
            labelled = Image.new("RGB", (thumb.width, thumb.height + LABEL_HEIGHT), BACKGROUND)
            labelled.paste(thumb, (0, LABEL_HEIGHT))
            ImageDraw.Draw(labelled).text((4, 7), name, fill=INK, font=_font())
            thumbs.append(labelled)
        width = max(t.width for t in thumbs)
        height = sum(t.height for t in thumbs) + GAP * (len(thumbs) - 1)
        index = Image.new("RGB", (width, height), BACKGROUND)
        y = 0
        for thumb in thumbs:
            index.paste(thumb, (0, y))
            y += thumb.height + GAP
        index.save(out / "_index.png", optimize=True)
        print(f"index: {out / '_index.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
