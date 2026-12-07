"""Measure garment colour with the corrected metric on an image that already exists.

    python scripts/measure_de00.py --output /tmp/full_dress.png --pair dress

Region: what changed between the person and the render, kept only where the
garment belongs (torso quad for the category), backdrop removed, boundary
eroded. Colour difference is CIEDE2000, not the Euclidean Lab norm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from tryon_studio.metrics import garment_colour_delta_de00, load_rgb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--pairs", default="examples/pairs.json")
    args = ap.parse_args()
    pairs = {p["name"]: p for p in json.loads(Path(args.pairs).read_text())}
    pair = pairs[args.pair]
    person = load_rgb(pair["person"])
    garment = load_rgb(pair["garment"])
    out = load_rgb(args.output)
    med_px, between, n = garment_colour_delta_de00(person, out, garment, pair["category"])
    print(json.dumps({
        "pair": args.pair,
        "output": args.output,
        "size": list(Image.open(args.output).size),
        "de00_median_pixel": None if med_px != med_px else round(med_px, 2),
        "de00_between_medians": None if between != between else round(between, 2),
        "region_pixels": n,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
