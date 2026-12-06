"""Draw the synthetic subject library the coverage matrix runs on.

These are not photographs and are never presented as such. They exist so the
matrix can be executed end to end - pose detection, torso estimate, warp, blend,
verification - across skin tones, builds, ages and poses, on a machine with no
photo rights and no network. A cell run on a drawn subject proves the pipeline
handles that shape; it proves nothing about realism, and the matrix file says so
per row.

Real-photo subjects are a separate axis in benchmarks/matrix.json and are marked
missing until the owner supplies photos with consent.

Usage: python scripts/make_matrix_assets.py --out benchmarks/subjects
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# Fitzpatrick-ish ramp, very light to very deep. RGB.
SKIN_TONES = {
    "i": (241, 208, 189),
    "ii": (230, 190, 165),
    "iii": (206, 160, 128),
    "iv": (170, 120, 86),
    "v": (120, 80, 56),
    "vi": (78, 52, 36),
}

HAIR_COLOURS = {
    "black": (30, 26, 24),
    "brown": (74, 52, 38),
    "blonde": (196, 160, 96),
    "grey": (176, 176, 176),
    "white": (226, 226, 226),
}

BACKGROUNDS = {
    "studio": (236, 238, 240),
    "indoor": (198, 186, 170),
    "outdoor": (176, 198, 214),
}

# build -> (shoulder half width, torso half width, hip half width, height scale)
BUILDS = {
    "slim": (58, 52, 56, 1.0),
    "average": (70, 68, 70, 1.0),
    "plus": (86, 92, 96, 1.0),
}


def draw_subject(
    *,
    height: int = 1024,
    width: int = 768,
    skin: str = "iii",
    hair: str = "brown",
    build: str = "average",
    age: int = 28,
    pose: str = "front",
    background: str = "studio",
    long_hair: bool = False,
    glasses: bool = False,
    hijab: bool = False,
    scale: float = 1.0,
) -> np.ndarray:
    """One standing figure, drawn flat, then posed by a shear/rotation."""
    skin_rgb = SKIN_TONES[skin]
    hair_rgb = HAIR_COLOURS[hair]
    img = np.full((height, width, 3), BACKGROUNDS[background], np.uint8)

    cx = width // 2
    shoulder, torso, hip = BUILDS[build][:3]
    shoulder = int(shoulder * scale)
    torso = int(torso * scale)
    hip = int(hip * scale)

    head_r = int(52 * scale)
    head_y = int(150 * scale)
    neck_top = head_y + head_r - 6
    shoulder_y = neck_top + int(46 * scale)
    waist_y = shoulder_y + int(230 * scale)
    hip_y = waist_y + int(90 * scale)
    knee_y = hip_y + int(230 * scale)
    foot_y = min(height - 8, knee_y + int(230 * scale))

    # legs first, so the torso overlaps them
    leg_w = int(torso * 0.55)
    cv2.rectangle(img, (cx - leg_w, hip_y), (cx - 6, foot_y), skin_rgb, -1)
    cv2.rectangle(img, (cx + 6, hip_y), (cx + leg_w, foot_y), skin_rgb, -1)

    # torso as a tapered polygon: shoulders, waist, hips
    torso_pts = np.array(
        [
            [cx - shoulder, shoulder_y],
            [cx + shoulder, shoulder_y],
            [cx + torso, waist_y],
            [cx + hip, hip_y],
            [cx - hip, hip_y],
            [cx - torso, waist_y],
        ],
        np.int32,
    )
    cv2.fillPoly(img, [torso_pts], skin_rgb)

    # arms down the sides
    arm_w = max(8, int(torso * 0.22))
    cv2.rectangle(
        img, (cx - shoulder - arm_w, shoulder_y), (cx - shoulder, waist_y + 40), skin_rgb, -1
    )
    cv2.rectangle(
        img, (cx + shoulder, shoulder_y), (cx + shoulder + arm_w, waist_y + 40), skin_rgb, -1
    )

    # head, then hair, then optional headwear and glasses
    cv2.circle(img, (cx, head_y), head_r, skin_rgb, -1)
    if long_hair:
        cv2.ellipse(img, (cx, head_y), (head_r + 12, head_r + 10), 0, 180, 360, hair_rgb, -1)
        cv2.rectangle(
            img,
            (cx - head_r - 14, head_y - 6),
            (cx - head_r + 6, shoulder_y + int(150 * scale)),
            hair_rgb,
            -1,
        )
        cv2.rectangle(
            img,
            (cx + head_r - 6, head_y - 6),
            (cx + head_r + 14, shoulder_y + int(150 * scale)),
            hair_rgb,
            -1,
        )
    else:
        cv2.ellipse(img, (cx, head_y), (head_r + 4, head_r - 6), 0, 180, 360, hair_rgb, -1)

    if age >= 60:
        # thinning, greyer hair and a couple of age lines: a cue, not a face
        cv2.ellipse(img, (cx, head_y), (head_r + 2, head_r - 14), 0, 180, 360, (200, 200, 200), -1)
        for dy in (-12, 0, 12):
            cv2.line(
                img,
                (cx - 18, head_y + 12 + dy),
                (cx + 18, head_y + 12 + dy),
                tuple(int(c * 0.85) for c in skin_rgb),
                1,
            )

    if hijab:
        cv2.ellipse(img, (cx, head_y - 4), (head_r + 16, head_r + 18), 0, 0, 360, (70, 90, 120), -1)
        cv2.circle(img, (cx, head_y + 2), head_r - 2, skin_rgb, -1)
        cv2.rectangle(
            img,
            (cx - head_r - 16, head_y),
            (cx - head_r + 8, shoulder_y + 40),
            (70, 90, 120),
            -1,
        )
        cv2.rectangle(
            img,
            (cx + head_r - 8, head_y),
            (cx + head_r + 16, shoulder_y + 40),
            (70, 90, 120),
            -1,
        )

    if glasses:
        eye_y = head_y - 6
        for dx in (-20, 20):
            cv2.circle(img, (cx + dx, eye_y), 12, (40, 40, 40), 2)
        cv2.line(img, (cx - 8, eye_y), (cx + 8, eye_y), (40, 40, 40), 2)

    # eyes as two marks, so a face detector has something face-shaped to find
    for dx in (-20, 20):
        cv2.circle(img, (cx + dx, head_y - 8), 4, (40, 36, 34), -1)

    if pose == "side":
        matrix = cv2.getAffineTransform(
            np.float32([[0, 0], [width, 0], [0, height]]),
            np.float32([[width * 0.22, 0], [width * 0.78, 0], [width * 0.22, height]]),
        )
        img = cv2.warpAffine(img, matrix, (width, height), borderValue=BACKGROUNDS[background])
    elif pose == "three-quarter":
        matrix = cv2.getRotationMatrix2D((cx, height // 2), 12.0, 1.0)
        img = cv2.warpAffine(img, matrix, (width, height), borderValue=BACKGROUNDS[background])
    elif pose == "seated":
        # shorten the legs: the figure reads as sitting at this scale
        img[hip_y + int(150 * scale) :] = BACKGROUNDS[background]

    rng = np.random.default_rng(abs(hash((skin, hair, build, age, pose, background))) % 2**32)
    noise = rng.integers(-4, 4, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


SUBJECTS = [
    # id, kwargs
    ("m-slim-light-25-front", dict(skin="ii", hair="brown", build="slim", age=25)),
    ("m-average-medium-30-front", dict(skin="iii", hair="black", build="average", age=30)),
    ("m-plus-deep-35-front", dict(skin="vi", hair="black", build="plus", age=35)),
    (
        "m-tall-slim-medium-45-front",
        dict(skin="iv", hair="black", build="slim", age=45, scale=1.12),
    ),
    (
        "m-short-average-light-55-front",
        dict(skin="i", hair="grey", build="average", age=55, scale=0.88),
    ),
    ("m-plus-medium-70-front", dict(skin="v", hair="white", build="plus", age=70)),
    ("w-slim-light-24-front", dict(skin="i", hair="blonde", build="slim", age=24)),
    (
        "w-average-medium-32-front",
        dict(skin="iii", hair="brown", build="average", age=32, long_hair=True),
    ),
    ("w-plus-deep-29-front", dict(skin="vi", hair="black", build="plus", age=29)),
    (
        "w-average-light-40-hijab",
        dict(skin="ii", hair="black", build="average", age=40, hijab=True),
    ),
    ("w-slim-medium-65-glasses", dict(skin="iv", hair="grey", build="slim", age=65, glasses=True)),
    (
        "w-average-deep-50-front",
        dict(skin="v", hair="black", build="average", age=50, long_hair=True),
    ),
]

POSES = ["front", "three-quarter", "side", "seated"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="benchmarks/subjects")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written = []
    for subject_id, kwargs in SUBJECTS:
        for pose in POSES:
            img = draw_subject(pose=pose, **kwargs)
            name = f"{subject_id}-{pose}.png"
            path = out / name
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            written.append(
                {
                    "id": f"{subject_id}-{pose}",
                    "path": str(path),
                    "subject": subject_id,
                    "pose": pose,
                    "synthetic": True,
                    **{k: v for k, v in kwargs.items() if k != "scale"},
                    "scale": kwargs.get("scale", 1.0),
                }
            )

    (out / "subjects.json").write_text(json.dumps(written, indent=2) + "\n")
    print(f"wrote {len(written)} subjects to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
