"""Measure the region mask against the dress pair, on CPU, with no model.

The fixture keypoints below were placed by eye on
``docs/evaluation-images/ca-input-one-pieces.jpg`` (576x768) to exercise the
geometry. They are not detector output, so the metrics that depend on where a
joint is - the hem-to-ankle distance above all - measure the code, not a pose
estimator. Replacing them with DWPose output is the next step and needs no
change here beyond the JSON.

Usage:
    python3 validate_region_mask.py PERSON_IMAGE [--out PREFIX]
"""

from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from region_mask import Joint, identity_boxes, region_mask, silhouette, sleeve_extent, sleeve_mode

# Hand-placed on the 576x768 person photo, COCO order. Confidence 1.0 because
# these are not detector outputs and a fake score would hide that.
HAND_KEYPOINTS = {
    "nose": (272, 92),
    "left_eye": (259, 86),
    "right_eye": (285, 86),
    "left_ear": (243, 92),
    "right_ear": (301, 92),
    "left_shoulder": (232, 148),
    "right_shoulder": (313, 148),
    "left_elbow": (205, 252),
    "right_elbow": (341, 252),
    "left_wrist": (198, 352),
    "right_wrist": (348, 352),
    "left_hip": (234, 360),
    "right_hip": (313, 360),
    "left_knee": (240, 520),
    "right_knee": (309, 520),
    "left_ankle": (243, 652),
    "right_ankle": (308, 652),
}


def load_keypoints(path: str | None = None) -> dict[str, Joint]:
    """Hand-placed by default; ``--keypoints FILE`` takes detector output."""
    if path:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        return {
            name: Joint(x=float(v["x"]), y=float(v["y"]), confidence=float(v.get("confidence", 1.0)))
            for name, v in raw.items()
        }
    return {name: Joint(x=float(x), y=float(y), confidence=1.0) for name, (x, y) in HAND_KEYPOINTS.items()}


def jeans_region(rgb: np.ndarray, kp: dict[str, Joint]) -> np.ndarray:
    """The person's own jeans: dark, blue-leaning, and between hip and ankle.

    Bounded by the keypoints so the floor shadow, which is also dark and cool,
    cannot count as jeans.
    """
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    dark = (r < 110) & (g < 110) & (b < 140)
    blue = b > r + 8
    hip_y = min(kp["left_hip"].y, kp["right_hip"].y)
    ankle_y = max(kp["left_ankle"].y, kp["right_ankle"].y)
    # Side-agnostic: a detector may label the person's own left as the image
    # right, so take the extent over every leg joint rather than one side.
    xs = [kp[n].x for n in ("left_hip", "right_hip", "left_knee", "right_knee",
                            "left_ankle", "right_ankle")]
    left_x = min(xs) - 25
    right_x = max(xs) + 25
    band = np.zeros(rgb.shape[:2], bool)
    band[int(hip_y):int(ankle_y), int(left_x):int(right_x)] = True
    return dark & blue & band


def jeans_missed_report(region: np.ndarray, jeans: np.ndarray) -> dict:
    """Where the jeans the mask misses actually are, by row band."""
    missed = jeans & ~region
    rows = np.nonzero(missed.any(axis=1))[0]
    if rows.size == 0:
        return {"pixels": 0}
    bands = {}
    for lo in range(int(rows.min()) // 40 * 40, int(rows.max()) + 1, 40):
        bands[f"{lo}-{lo + 39}"] = int(missed[lo:lo + 40].sum())
    return {"pixels": int(missed.sum()), "rows": [int(rows.min()), int(rows.max())],
            "by_40_row_band": {k: v for k, v in bands.items() if v}}


def largest_component(mask: np.ndarray, scale: int = 6) -> np.ndarray:
    """Keep the biggest connected blob, the way own_parser.foreground_mask does.

    Pure Python BFS on a downscaled grid, then scaled back, so this module and
    the validator need no OpenCV.
    """
    small = mask[::scale, ::scale]
    height, width = small.shape
    seen = np.zeros_like(small, dtype=bool)
    best: list[tuple[int, int]] = []
    for sy in range(height):
        for sx in range(width):
            if not small[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            blob = []
            while stack:
                y, x = stack.pop()
                blob.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width and small[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(blob) > len(best):
                best = blob
    out = np.zeros((height, width), bool)
    for y, x in best:
        out[y, x] = True
    full = np.zeros_like(mask)
    full[::scale, ::scale] = out
    # Grow the coarse grid back to full size.
    for dy in range(scale):
        for dx in range(scale):
            full[dy:, dx:] |= full[: full.shape[0] - dy, : full.shape[1] - dx]
    return full


def blob_mask(person: np.ndarray) -> np.ndarray:
    """What the stand-in produces today: the person, all of it, one label.

    This is own_parser.foreground_mask's recipe - a border-colour separation
    at tolerance 18, then the largest blob - so the comparison is against the
    thing we actually ship, not a weaker straw man.
    """
    rgb = np.asarray(person)[..., :3].astype(np.int16)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    background = np.median(border, axis=0)
    return largest_component(np.linalg.norm(rgb - background, axis=2) > 18.0)


def main() -> int:
    path = sys.argv[1]
    prefix = "region-mask"
    if "--out" in sys.argv:
        prefix = sys.argv[sys.argv.index("--out") + 1]
    keypoint_file = None
    if "--keypoints" in sys.argv:
        keypoint_file = sys.argv[sys.argv.index("--keypoints") + 1]
    garment = None
    if "--garment" in sys.argv:
        garment = np.asarray(Image.open(sys.argv[sys.argv.index("--garment") + 1]).convert("RGB"))

    person = np.asarray(Image.open(path).convert("RGB"))
    height, width = person.shape[:2]
    kp = load_keypoints(keypoint_file)
    size = (width, height)

    mask = region_mask(size, kp, "one-pieces", person=person, garment=garment)
    region = mask > 127
    blob = blob_mask(person)
    jeans = jeans_region(person, kp)

    ankle_y = max(kp["left_ankle"].y, kp["right_ankle"].y)
    rows = np.nonzero(region.any(axis=1))[0]
    hem_row = float(rows.max()) if rows.size else float("nan")
    hem_delta_pct = abs(hem_row - ankle_y) / height * 100.0

    below_hem = jeans & (np.arange(height)[:, None] > 0)
    jeans_covered = float((region & jeans).sum()) / max(1, int(jeans.sum()))

    # The region before dilation and feathering, so edge spill from the 4 px
    # dilation is not reported as a region that reaches a hand.
    sharp = region_mask(size, kp, "one-pieces", person=person, dilate_px=0, feather_px=0) > 127

    boxes = identity_boxes(kp, size)
    leakage = {}
    leakage_sharp = {}
    for name, (x0, y0, x1, y1) in boxes.items():
        box = np.zeros((height, width), bool)
        box[y0:y1, x0:x1] = True
        leakage[name] = int((region & box).sum())
        leakage_sharp[name] = int((sharp & box).sum())

    grey = region & ~blob
    grey_fraction = float(grey.sum()) / max(1, int(region.sum()))
    blob_inside = int(blob.sum())
    region_inside = int(region.sum())

    print(json.dumps({
        "image": path,
        "sleeve_mode": sleeve_mode(garment),
        "sleeve_extent": None if garment is None else round(sleeve_extent(garment), 3),
        "size": [width, height],
        "ankle_y": ankle_y,
        "hem_row": hem_row,
        "hem_delta_pct_of_height": round(hem_delta_pct, 2),
        "hem_rule_2pct": hem_delta_pct <= 2.0,
        "jeans_pixels": int(jeans.sum()),
        "jeans_covered_fraction": round(jeans_covered, 3),
        "jeans_rule_0_9": jeans_covered >= 0.9,
        "leakage_pixels": leakage,
        "leakage_pixels_before_dilation": leakage_sharp,
        "no_leakage_before_dilation": all(v == 0 for v in leakage_sharp.values()),
        "mask_outside_blob_fraction": round(grey_fraction, 4),
        "mask_pixels": region_inside,
        "blob_pixels": blob_inside,
        "mask_over_blob": round(region_inside / max(1, blob_inside), 3),
        "jeans_missed": jeans_missed_report(region, jeans),
    }, indent=2))

    # Overlay for the eye: the mask in red at 45 percent over the photo.
    overlay = person.copy().astype(np.float32)
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.45
    red = np.array([220, 40, 40], dtype=np.float32)
    overlay = overlay * (1 - alpha) + red * alpha
    out = Image.fromarray(overlay.clip(0, 255).astype(np.uint8))
    out.save(f"{prefix}-overlay.png")

    # Side by side: today's blob on the left, the region mask on the right.
    def tint(m: np.ndarray, colour: tuple[int, int, int]) -> Image.Image:
        base = person.copy().astype(np.float32)
        a = (m.astype(np.float32) / 255.0)[..., None] * 0.45
        c = np.array(colour, dtype=np.float32)
        return Image.fromarray((base * (1 - a) + c * a).clip(0, 255).astype(np.uint8))

    left = tint((blob * 255).astype(np.uint8), (40, 90, 220))
    right = tint(mask, (220, 40, 40))
    sheet = Image.new("RGB", (width * 2 + 12, height), (255, 255, 255))
    sheet.paste(left, (0, 0))
    sheet.paste(right, (width + 12, 0))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), "blob: the person, one label", fill=(0, 0, 0))
    d.text((width + 20, 8), "region: garment and person", fill=(0, 0, 0))
    sheet.save(f"{prefix}-compare.png")
    print(f"wrote {prefix}-overlay.png and {prefix}-compare.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
