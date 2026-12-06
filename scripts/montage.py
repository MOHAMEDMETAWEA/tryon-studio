"""Tile a run's output images into one labelled sheet, for looking at them.

    python scripts/montage.py --dir bench/fashn/2026... --out montage.png

Every number in docs/benchmarks.md is paired with an eye check; this is the
sheet that check happens on. Rows are grouped by pair, columns by configuration,
so two step counts sit next to each other on the same garment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

TILE_HEIGHT = 520
PAD = 10
LABEL = 22


def _label(path: Path) -> str:
    return path.stem.replace("_seed42", "").replace("_", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="run directory of PNG outputs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--height", type=int, default=TILE_HEIGHT)
    args = parser.parse_args()

    run_dir = Path(args.dir)
    files = sorted(p for p in run_dir.glob("*.png") if "_sheet" not in p.stem)
    files = [p for p in files if "montage" not in p.stem]
    if not files:
        raise SystemExit(f"no output images in {run_dir}")

    tiles = []
    for path in files:
        img = Image.open(path).convert("RGB")
        scale = args.height / img.height
        tiles.append((_label(path), img.resize((max(1, round(img.width * scale)), args.height))))

    columns = max(1, args.columns)
    rows = (len(tiles) + columns - 1) // columns
    cell_w = max(t.width for _, t in tiles) + PAD
    cell_h = args.height + LABEL + PAD
    sheet = Image.new("RGB", (cell_w * min(columns, len(tiles)), cell_h * rows), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)
    for index, (label, tile) in enumerate(tiles):
        col, row = index % columns, index // columns
        x, y = col * cell_w + PAD // 2, row * cell_h + LABEL
        sheet.paste(tile, (x, y))
        draw.text((x, y - LABEL + 4), label, fill=(20, 20, 20))

    out = Path(args.out)
    sheet.save(out)
    print(f"{len(tiles)} tiles -> {out} ({sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
