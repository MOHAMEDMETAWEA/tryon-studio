"""Build the mask the try-on pipeline needs: the region a garment replaces.

Why this file exists. The masked path in ``fashn_vton`` asks the human parser
for a per-pixel class map and fills every pixel whose class is inside the
category's body coverage with grey. Our licence-clean stand-in answers with a
"where the person is" blob labelled as one garment class, so on the masked path
it would grey out the whole body instead of the region the garment replaces.
That is the defect this module is written against: the mask has to be the
garment's region intersected with the person, not the person alone.

The region is built from pose keypoints, so it needs no learned model and no
GPU. Everything here is numpy and PIL; there is no new dependency.

What it does, in order:

1. Drop keypoints below ``conf_min``. A missing joint is not guessed at: the
   limb it belongs to is skipped rather than drawn to a wrong place.
2. Build the region for the category:
   * ``tops`` - torso polygon plus shoulder-elbow and elbow-wrist capsules.
   * ``bottoms`` - hip-knee and knee-ankle capsules, and for a lower garment the
     mask runs to the ankle, never stopping at the new hem. Stopping at the hem
     is exactly how the person's own jeans survive under a dress.
   * ``one-pieces`` - the union of both.
3. Side-on poses: when the hips are much narrower than the shoulders in the
   image, the keypoint spread is not body width, so capsules are replaced by
   y-bands (neck-hip, hip-knee, knee-ankle), each filled to the silhouette's
   horizontal extent in that band.
4. Intersect with the person silhouette, dilate a few pixels, feather the edge.

The silhouette here is a plain background separation, the same idea as
``tryon_studio.engines.own_parser.foreground_mask`` without OpenCV. It assumes
a plain backdrop, which is what a product photo has; a busy background needs
the largest-blob step that module already does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Regions that must never be touched: a mask that reaches a face or a hand is
# a defect the shopper sees immediately.
IDENTITY_JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")


@dataclass(frozen=True)
class Joint:
    x: float
    y: float
    confidence: float = 1.0


def _pt(keypoints: dict[str, Joint], name: str, conf_min: float) -> tuple[float, float] | None:
    joint = keypoints.get(name)
    if joint is None or joint.confidence < conf_min:
        return None
    return (joint.x, joint.y)


def _mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _torso_width(shoulders: tuple[tuple[float, float], tuple[float, float]] | None,
                 hips: tuple[tuple[float, float], tuple[float, float]] | None) -> float:
    for pair in (hips, shoulders):
        if pair is not None:
            return abs(pair[1][0] - pair[0][0])
    return 0.0


def _towards(a: tuple[float, float], b: tuple[float, float], inset: float) -> tuple[float, float]:
    """The point ``inset`` pixels back from ``b`` along the bone a->b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length <= inset or length == 0:
        return b
    return (b[0] - dx / length * inset, b[1] - dy / length * inset)


def _draw_capsule(draw: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float],
                  radius: float, fill: int = 255) -> None:
    """A limb: a thick line with round ends, which is what a capsule is."""
    draw.line([a, b], fill=fill, width=max(1, int(round(radius * 2))))
    for x, y in (a, b):
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill)


def silhouette(image: np.ndarray, tolerance: float = 9.0) -> np.ndarray:
    """Where the person is, against a plain backdrop.

    Same idea as ``own_parser.foreground_mask``: estimate the backdrop from the
    border, keep everything far enough from it. No morphology and no largest
    blob, because the caller intersects this with a body region that is already
    confined to the person.
    """
    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    rgb = rgb[..., :3].astype(np.int16)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - background, axis=2)
    mask = distance > tolerance
    # A garment close in tone to the backdrop punches holes in its own
    # silhouette; close them, or the intersection removes the garment.
    closed = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    closed = closed.filter(ImageFilter.MinFilter(9))
    return np.asarray(closed) > 127


def _y_band_region(mask: Image.Image, silhouette_mask: np.ndarray, top: float, bottom: float,
                   centre_x: float, half_width: float) -> None:
    """Fill each row between ``top`` and ``bottom`` to the silhouette's extent.

    This is the side-on fallback: when left and right keypoints are nearly on
    top of each other, their spread is not body width, but the silhouette's
    horizontal extent in a row still is.
    """
    height, width = silhouette_mask.shape
    y0 = max(0, int(top))
    y1 = min(height - 1, int(bottom))
    x0 = max(0, int(centre_x - half_width))
    x1 = min(width, int(centre_x + half_width) + 1)
    pixels = mask.load()
    for y in range(y0, y1 + 1):
        row = silhouette_mask[y, x0:x1]
        columns = np.nonzero(row)[0]
        if columns.size == 0:
            continue
        for x in range(x0 + int(columns[0]), x0 + int(columns[-1]) + 1):
            pixels[x, y] = 255


def garment_silhouette(garment: np.ndarray) -> np.ndarray:
    """The garment's own shape: its alpha when it has one, else a border cut."""
    arr = np.asarray(garment)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[..., 3]
        # An opaque alpha channel says nothing about the garment's shape, and
        # several of our assets carry one, so only trust alpha that varies.
        if float((alpha < 250).mean()) > 0.02:
            return alpha > 127
    return silhouette(arr)


def sleeve_extent(garment: np.ndarray) -> float:
    """How far down a garment its sleeves reach, as a share of its own height.

    A t-shirt is widest at the sleeve line and narrows to the body within a
    short distance. A long-sleeve shirt keeps that extra width most of the way
    down, because the sleeves hang beside the body. Counting the rows that are
    wider than 1.15x the body width separates the two without knowing anything
    about the garment but its shape.
    """
    mask = garment_silhouette(garment)
    # A white garment on a white background has no separable shape - the repo
    # already refuses that pair on the composite engine for the same reason.
    # Say so instead of returning a confident zero, which would read as "short
    # sleeve" and mask a long sleeve at the elbow.
    if mask.mean() > 0.70:
        return -1.0
    # A separation that fills the frame has not found the garment: the white
    # shirt on a white backdrop lands here, its own shadow taken for cloth.
    rows_any = np.nonzero(mask.any(axis=1))[0]
    cols_any = np.nonzero(mask.any(axis=0))[0]
    if rows_any.size and cols_any.size:
        touches = (rows_any[0] == 0 and rows_any[-1] == mask.shape[0] - 1
                   and cols_any[0] == 0 and cols_any[-1] == mask.shape[1] - 1)
        if touches:
            return -1.0
    rows = np.nonzero(mask.any(axis=1))[0]
    if rows.size < 10:
        return -1.0
    top, bottom = int(rows.min()), int(rows.max())
    widths = mask[top:bottom + 1].sum(axis=1).astype(float)
    if widths.size == 0:
        return 0.0
    body = float(np.median(widths[int(widths.size * 0.6):])) if widths.size > 4 else float(np.median(widths))
    if body <= 0:
        return -1.0
    # A garment has a shape: wide at the sleeves, narrower at the body. A
    # silhouette with no width variation is not a garment outline, it is a
    # failed separation, and a confident "short sleeve" from it would mask a
    # long sleeve at the elbow.
    if widths.size > 4 and float(widths.std()) / max(1.0, float(widths.mean())) < 0.12:
        return -1.0
    wide = int((widths > body * 1.15).sum())
    extent = wide / float(widths.size)
    # No row wider than the body at all means the separation never found the
    # sleeves - a real garment always has them. Treat that as unknown rather
    # than as a confident short sleeve.
    return -1.0 if extent <= 0.02 else extent


def sleeve_mode(garment: np.ndarray | None, long_threshold: float = 0.45) -> str:
    """``long``, ``short`` or ``unknown``, from the garment's own shape.

    Without a garment asset there is nothing that knows where the sleeve ends,
    so the caller falls back to the elbow: greying a bare forearm is the worse
    of the two errors, because it invents clothing over skin.
    """
    if garment is None:
        return "unknown"
    extent = sleeve_extent(garment)
    if extent < 0:
        return "unknown"
    return "long" if extent >= long_threshold else "short"


def _leg_bands(mask: Image.Image, silhouette_mask: np.ndarray, top: float, bottom: float,
               centres: tuple[float, float], half: float) -> None:
    """Fill each row between ``top`` and ``bottom`` around each leg's centre.

    Only silhouette pixels inside the span are filled, so the gap between the
    legs and the backdrop beside them stay out of the mask, while the outer
    edge of the leg - where the jeans actually are - is followed exactly.
    """
    height, width = silhouette_mask.shape
    y0 = max(0, int(top))
    y1 = min(height - 1, int(bottom))
    pixels = mask.load()
    for y in range(y0, y1 + 1):
        for centre_x in centres:
            x0 = max(0, int(centre_x - half))
            x1 = min(width, int(centre_x + half) + 1)
            columns = np.nonzero(silhouette_mask[y, x0:x1])[0]
            if columns.size == 0:
                continue
            for x in range(x0 + int(columns[0]), x0 + int(columns[-1]) + 1):
                pixels[x, y] = 255


def region_mask(
    size: tuple[int, int],
    keypoints: dict[str, Joint],
    category: str,
    *,
    person: np.ndarray | None = None,
    garment: np.ndarray | None = None,
    sleeve: str = "auto",
    conf_min: float = 0.3,
    pad_fraction: float = 0.15,
    dilate_px: int = 4,
    feather_px: int = 6,
) -> np.ndarray:
    """The region a garment of ``category`` replaces, as a feathered uint8 mask.

    ``person`` is the photo the mask will be applied to; when it is given the
    region is intersected with the person silhouette, which is what keeps grey
    off the backdrop. Without it the region alone is returned.
    """
    width, height = size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    ls = _pt(keypoints, "left_shoulder", conf_min)
    rs = _pt(keypoints, "right_shoulder", conf_min)
    lh = _pt(keypoints, "left_hip", conf_min)
    rh = _pt(keypoints, "right_hip", conf_min)
    le = _pt(keypoints, "left_elbow", conf_min)
    re = _pt(keypoints, "right_elbow", conf_min)
    lw = _pt(keypoints, "left_wrist", conf_min)
    rw = _pt(keypoints, "right_wrist", conf_min)
    lk = _pt(keypoints, "left_knee", conf_min)
    rk = _pt(keypoints, "right_knee", conf_min)
    la = _pt(keypoints, "left_ankle", conf_min)
    ra = _pt(keypoints, "right_ankle", conf_min)
    neck = _pt(keypoints, "nose", conf_min)

    shoulders = (ls, rs) if ls and rs else None
    hips = (lh, rh) if lh and rh else None
    torso_w = _torso_width(shoulders, hips)
    pad = max(2.0, torso_w * pad_fraction)

    wants_upper = category in ("tops", "one-pieces", "outerwear")
    wants_lower = category in ("bottoms", "one-pieces")

    # Side-on: hips much narrower than shoulders means the spread is foreshortened.
    side_on = False
    if shoulders and hips and torso_w > 0:
        side_on = abs(hips[1][0] - hips[0][0]) < 0.5 * torso_w

    if wants_upper and shoulders:
        top = (min(ls[1], rs[1]) if ls and rs else shoulders[0][1]) - pad * 0.5
        if hips:
            bottom = max(lh[1], rh[1]) + pad
            draw.polygon([ls, rs, rh, lh], fill=255)
        else:
            bottom = shoulders[0][1] + torso_w * 1.6
            draw.polygon(
                [ls, rs, (rs[0], bottom), (ls[0], bottom)], fill=255
            )
        # Sleeves follow the bone, not a fixed offset, so a bent arm still works.
        # Where the sleeve ends is a property of the garment, not the category:
        # a long-sleeve shirt masked to the elbow leaves a bare forearm visible,
        # and a t-shirt masked to the wrist greys a bare arm. The first is the
        # worse error, so with no garment asset the mask stops at the elbow.
        mode = sleeve if sleeve != "auto" else sleeve_mode(garment)
        for shoulder, elbow, wrist in ((ls, le, lw), (rs, re, rw)):
            if shoulder and elbow:
                _draw_capsule(draw, shoulder, elbow, max(pad, torso_w * 0.11))
            if elbow and wrist and mode == "long":
                # A cuff ends at the wrist; the hand is not garment. Stop the
                # capsule a little short so the end cap cannot reach the palm.
                end = _towards(elbow, wrist, inset=8.0)
                _draw_capsule(draw, elbow, end, max(pad * 0.8, torso_w * 0.09))
        if side_on and neck:
            _y_band_region(mask, silhouette(person) if person is not None else np.zeros((height, width), bool),
                           top, bottom, centre_x=neck[0], half_width=torso_w * 1.2)

    if wants_lower and hips:
        centre_x = _mid(lh, rh)[0]
        hip_y = max(lh[1], rh[1])
        # A lower garment runs to the ankle: the hem of the garment being
        # replaced is not the hem of the one going on.
        ankle_y = max(la[1], ra[1]) if la and ra else (
            la[1] if la else (ra[1] if ra else None)
        )
        if ankle_y is None and lk and rk:
            ankle_y = max(lk[1], rk[1]) + (max(lk[1], rk[1]) - hip_y) * 0.9
        if ankle_y is None:
            ankle_y = height - 1
        half_width = torso_w * 0.62 + pad
        if side_on:
            _y_band_region(
                mask,
                silhouette(person) if person is not None else np.zeros((height, width), bool),
                hip_y - pad,
                ankle_y,
                centre_x=centre_x,
                half_width=half_width,
            )
        else:
            # Follow the silhouette row by row around each leg. A capsule has
            # one radius and a leg does not: fixed radii left about 15 px of
            # jeans uncovered down the outside of each thigh.
            sil = silhouette(person) if person is not None else None
            if sil is not None:
                # A hand at rest hangs beside the hip, inside the leg's span,
                # and is part of the silhouette. It is not garment: block it.
                allowed = np.ones(sil.shape, bool)
                for x0, y0, x1, y1 in identity_boxes(keypoints, size, conf_min).values():
                    allowed[y0:y1, x0:x1] = False
                _leg_bands(mask, sil & allowed, hip_y - pad, ankle_y,
                           centres=(lh[0], rh[0]), half=torso_w * 0.55)
            else:
                for hip, knee, ankle in ((lh, lk, la), (rh, rk, ra)):
                    if knee:
                        _draw_capsule(draw, hip, knee, max(pad, torso_w * 0.16))
                    if knee and ankle:
                        _draw_capsule(draw, knee, ankle, max(pad * 0.8, torso_w * 0.13))
            # Close the gap between the two legs, hip to hip and no wider:
            # a connector sized off the torso reaches the hands at rest.
            draw.line([(lh[0], hip_y), (rh[0], hip_y)], fill=255, width=max(1, int(pad * 2)))

    region = np.asarray(mask) > 127

    if person is not None:
        region = region & silhouette(person)

    out = Image.fromarray((region * 255).astype(np.uint8))
    if dilate_px > 0:
        out = out.filter(ImageFilter.MaxFilter(dilate_px * 2 + 1))
    if feather_px > 0:
        out = out.filter(ImageFilter.GaussianBlur(feather_px))
    return np.asarray(out)


def identity_boxes(keypoints: dict[str, Joint], size: tuple[int, int],
                   conf_min: float = 0.3, radius_fraction: float = 0.05) -> dict[str, tuple[int, int, int, int]]:
    """Boxes around the face, hands and feet, for the leakage check."""
    width, height = size
    r = max(6, int(min(width, height) * radius_fraction))
    boxes: dict[str, tuple[int, int, int, int]] = {}
    face = [p for p in (_pt(keypoints, n, conf_min) for n in IDENTITY_JOINTS) if p]
    if face:
        xs = [p[0] for p in face]
        ys = [p[1] for p in face]
        boxes["face"] = (
            max(0, int(min(xs)) - r), max(0, int(min(ys)) - r),
            min(width, int(max(xs)) + r), min(height, int(max(ys)) + r),
        )
    # A hand hangs below the wrist joint; a long sleeve legitimately reaches
    # the wrist, so the wrist itself is not an exclusion.
    for name in ("left_wrist", "right_wrist"):
        point = _pt(keypoints, name, conf_min)
        if point is None:
            continue
        boxes[name.replace("wrist", "hand")] = (
            max(0, int(point[0]) - r), min(height, int(point[1]) + 4),
            min(width, int(point[0]) + r), min(height, int(point[1]) + 60),
        )
    # A foot is below the ankle joint, not centred on it.
    for name in ("left_ankle", "right_ankle"):
        point = _pt(keypoints, name, conf_min)
        if point is None:
            continue
        boxes[name] = (
            max(0, int(point[0]) - r), min(height, int(point[1]) + 6),
            min(width, int(point[0]) + r), min(height, int(point[1]) + 70),
        )
    return boxes
