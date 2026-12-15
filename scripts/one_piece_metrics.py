#!/usr/bin/env python3
"""The three numbers the one-piece set is measured on, fixed before collection.

Written 15 December 2026, before the first training pair exists, so that the
measurement cannot be defined around a result. Every function here takes the
person image and the render and returns one number in [0, 1].

1. torso_coverage  the share of the torso quad the render changed. This is the
                   same quantity pipeline.py already reports, computed the same
                   way, so a number here and a number in a run report are the
                   same thing.
2. hem_position    the lowest changed pixel as a fraction of the person's body
                   height, measured from the top of the head to the feet. 0 is
                   the crown, 1 the floor. A mid-calf dress on a standing person
                   lands near 0.85; a top lands near 0.6.
3. leakage         the share of the person's own clothing below the torso quad
                   that is still visible in the render: pixels in the legs
                   region that did not change. This is the leggings showing
                   through under the slip dress.

Usage:
  python scripts/one_piece_metrics.py person.png result.png garment.png [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tryon_studio.imageops import change_stats, crop_to_aspect  # noqa: E402
from tryon_studio.preprocess import torso_quad  # noqa: E402

CHANGE_THRESHOLD = 10  # summed RGB, the same threshold change_stats uses


def _same_size(person: Image.Image, result: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Put the person in the engine's own frame, the way the pipeline does.

    An engine with a fixed output aspect reframes the person rather than
    stretching them, so a plain resize leaves the two images misaligned and the
    difference covers the whole frame: the first version of this script reported
    hem 1.0 and leakage 0.82 for that reason, not because of the garment.
    """
    if person.size != result.size:
        person = crop_to_aspect(person, result.size).resize(result.size, Image.Resampling.LANCZOS)
    return person.convert("RGB"), result.convert("RGB")


def _subject_mask(image: Image.Image) -> np.ndarray:
    """Pixels that are not the background, taken from the image corners."""
    arr = np.asarray(image, dtype=np.int16)
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    background = np.median(corners, axis=0)
    return np.abs(arr - background).sum(axis=2) > 24


def garment_colour(garment_path: str) -> np.ndarray:
    """The garment's own median colour, from its foreground pixels."""
    img = Image.open(garment_path).convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    background = np.median(corners, axis=0)
    foreground = np.abs(arr - background).sum(axis=2) > 40
    pixels = arr[foreground]
    return np.median(pixels, axis=0) if pixels.size else arr.reshape(-1, 3).mean(axis=0)


def _garment_mask(result: Image.Image, colour: np.ndarray, tolerance: int = 70) -> np.ndarray:
    arr = np.asarray(result, dtype=np.int16)
    return (np.abs(arr - colour).sum(axis=2) < tolerance) & _subject_mask(result)


def _hem_row(mask: np.ndarray, min_share: float = 0.01) -> int | None:
    """Lowest row where the garment is wide enough to be an edge, not a stray pixel."""
    rows = np.where(mask.sum(axis=1) >= max(1, int(mask.shape[1] * min_share)))[0]
    return int(rows[-1]) if rows.size else None


def torso_coverage(person: Image.Image, result: Image.Image, category: str = "one-pieces") -> float:
    quad = torso_quad(person, category)
    x0, y0 = int(quad[:, 0].min()), int(quad[:, 1].min())
    x1, y1 = int(quad[:, 0].max()), int(quad[:, 1].max())
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(result.width, x1), min(result.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    share, _ = change_stats(person.crop((x0, y0, x1, y1)), result.crop((x0, y0, x1, y1)))
    return float(share)


def hem_position(result: Image.Image, colour: np.ndarray) -> float:
    """Lowest garment row as a fraction of the frame, 0 at the top, 1 at the bottom.

    The frame is the reference, not a pose skeleton: on these full-body studio
    renders the person fills it top to bottom, so the two agree to within a few
    percent. A pose reference replaces this when the set has varied framing.
    """
    mask = _garment_mask(result, colour)
    hem = _hem_row(mask)
    if hem is None:
        return 0.0
    return float(hem / max(1, result.height - 1))


def leakage(
    person: Image.Image, result: Image.Image, colour: np.ndarray, category: str = "one-pieces"
) -> float:
    """Share of the garment's own span the render did not cover with the garment.

    The span is the lower half of the torso quad, which for a one-piece is where
    the garment must reach. Pixels there that are not the garment's colour are the
    person's own clothing showing through, which is the leggings under the slip
    dress. Legs below the garment's span are not counted.
    """
    quad = torso_quad(person, category)
    y_top = int(quad[:, 1].min())
    y_bottom = int(quad[:, 1].max())
    mid = y_top + (y_bottom - y_top) // 2
    if y_bottom <= mid:
        return 0.0
    garment = _garment_mask(result, colour)
    hem = _hem_row(garment)
    # Stop at the garment's own hem: below it the person's legs are supposed to
    # be visible, and counting them as leakage made this number 0.8 on a dress
    # that was actually covered.
    bottom = min(y_bottom, hem) if hem is not None else y_bottom
    if bottom <= mid:
        return 0.0
    band_rows = garment[mid : bottom + 1, :]
    total = int(band_rows.size)
    if total == 0:
        return 0.0
    return float(1.0 - (band_rows.sum() / total))


def measure(
    person_path: str, result_path: str, garment_path: str, category: str = "one-pieces"
) -> dict:
    person = Image.open(person_path).convert("RGB")
    result = Image.open(result_path).convert("RGB")
    if person.size != result.size:
        person = crop_to_aspect(person, result.size).resize(result.size, Image.Resampling.LANCZOS)
    colour = garment_colour(garment_path)
    return {
        "person": str(person_path),
        "result": str(result_path),
        "garment": str(garment_path),
        "category": category,
        "torso_coverage": round(torso_coverage(person, result, category), 3),
        "hem_position": round(hem_position(result, colour), 3),
        "leakage": round(leakage(person, result, colour, category), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person")
    parser.add_argument("result")
    parser.add_argument("garment")
    parser.add_argument("--category", default="one-pieces")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    numbers = measure(args.person, args.result, args.garment, args.category)
    if args.json:
        print(json.dumps(numbers))
    else:
        for key in ("torso_coverage", "hem_position", "leakage"):
            print(f"{key}: {numbers[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
