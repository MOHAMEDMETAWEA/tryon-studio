"""Cheap, dependency-light image analysis used by the CPU engine.

Everything here runs in milliseconds on one core. Face detection uses the Haar
cascade that ships with OpenCV; garment cut-out uses a border flood fill. Both
are heuristics, and the code says so where it matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .imageops import to_np


def _load_cascade():
    """Haar cascade if this OpenCV build ships the objdetect module.

    Some headless builds (OpenCV 5.x wheels at the time of writing) drop it.
    Missing cascade means "no face detection", never a crash.
    """
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    return None if cascade.empty() else cascade


_FRONTAL = _load_cascade()
FACE_DETECT_MIN_SIDE = 1000


def face_detector_available() -> bool:
    """False when this OpenCV build cannot load a face cascade at all.

    detect_faces returns [] in that case, which is indistinguishable from "there
    is no face here" - so callers that need to know whether a check actually ran
    have to ask this instead of trusting an empty list.
    """
    return _FRONTAL is not None


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def clip(self, width: int, height: int) -> Box:
        x0 = max(0, min(self.x, width - 1))
        y0 = max(0, min(self.y, height - 1))
        x1 = max(x0 + 1, min(self.x + self.w, width))
        y1 = max(y0 + 1, min(self.y + self.h, height))
        return Box(x0, y0, x1 - x0, y1 - y0)


def detect_faces(img: Image.Image, min_size: int = 40) -> list[Box]:
    """Return face boxes, largest first. Empty list means 'no face found'.

    Small frames are upscaled before detection: a full-body 576x768 render puts
    the face at about 30 pixels, which the cascade misses at native size and
    finds once the frame is enlarged. Boxes are mapped back to the caller's
    coordinates, so callers never see the scale factor.
    """
    if _FRONTAL is None:
        return []
    scale = 1.0
    short_side = min(img.size)
    if short_side < FACE_DETECT_MIN_SIDE:
        scale = FACE_DETECT_MIN_SIDE / short_side
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    gray = cv2.cvtColor(to_np(img), cv2.COLOR_RGB2GRAY)
    faces = _FRONTAL.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size)
    )
    boxes = [
        Box(round(x / scale), round(y / scale), round(w / scale), round(h / scale))
        for (x, y, w, h) in faces
    ]
    return sorted(boxes, key=lambda b: b.w * b.h, reverse=True)


CUTOUT_FALLBACK_COVERAGE = 0.20  # below this, retry with the fuller strategy set
FLAT_FRAME_STD = 2.0  # below this colour spread the frame has nothing to segment


def _box_coverage(mask: np.ndarray) -> float:
    """Fraction of the mask's own bounding box that the mask fills."""
    box = mask_bbox(mask)
    inside = mask[box.y : box.y + box.h, box.x : box.x + box.w] > 0
    return float(inside.mean()) if inside.size else 0.0


def garment_cutout(garment: Image.Image, tolerance: float = 20.0) -> tuple[np.ndarray, Box]:
    """Return (alpha mask, bounding box) for a garment photo.

    Uses the image's own alpha when present. Otherwise compares every pixel to
    the median border colour in LAB and keeps what differs. Works well for
    flat-lay product shots on a plain background; on a busy background the mask
    will keep too much, and the engine's verification step is what catches it.
    """
    rgb = to_np(garment)
    if garment.mode in ("RGBA", "LA"):
        alpha = np.asarray(garment.convert("RGBA"))[:, :, 3]
        mask: np.ndarray = (alpha > 16).astype(np.uint8) * 255
    else:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
        background = np.median(border, axis=0)
        distance = np.linalg.norm(lab - background, axis=2)
        mask = (distance > tolerance).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mask = largest_component(mask)
        # A white garment on a white background has almost no colour edge, so the
        # border-colour mask above finds specks of texture instead of a garment:
        # measured 4.4% of the garment box on
        # examples/garment_formal_shirt_generated.png. The input gate's fuller
        # strategy set (alpha, a tighter border colour, otsu, edges, grabcut) finds
        # the same garment at 74%, so fall back to it rather than refusing a photo a
        # customer will actually send.
        # A frame with no structure has nothing to segment: every strategy would
        # report specks, and GrabCut on a featureless image does not converge
        # quickly (measured: over 100 s on a flat 600x600 frame). Refuse it the way
        # the engine always has instead of hunting for a garment that is not there.
        if _box_coverage(mask) < CUTOUT_FALLBACK_COVERAGE and float(np.std(rgb)) >= FLAT_FRAME_STD:
            from .inputs import segment_garment  # local: inputs imports this module

            # The fuller set includes GrabCut, which is the slow one: run it on a
            # bounded copy (512 px long side) and lift the mask back, so a large
            # product shot cannot turn a request into a minute of work.
            w0, h0 = garment.size
            scale = min(1.0, 512.0 / max(w0, h0))
            small = (
                garment
                if scale >= 1.0
                else garment.resize((max(1, round(w0 * scale)), max(1, round(h0 * scale))))
            )
            best, _strategy, coverage = segment_garment(small)
            if coverage > _box_coverage(mask):
                if small.size != garment.size:
                    best = cv2.resize(best, (w0, h0), interpolation=cv2.INTER_NEAREST)
                mask = (best > 0).astype(np.uint8) * 255
    return mask, mask_bbox(mask)


def person_silhouette(person: Image.Image, tolerance: float = 18.0) -> np.ndarray:
    """Rough person mask for studio-style photos: everything unlike the border.

    Same trick as the garment cut-out, applied to the whole person. Fails on
    busy backgrounds, which is why the composite engine is documented as a
    baseline for clean photos only.
    """
    rgb = to_np(person)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    mask = (distance > tolerance).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = largest_component(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    return mask


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob; drop specks and stray corners."""
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return ((labels == best).astype(np.uint8)) * 255


def mask_bbox(mask: np.ndarray) -> Box:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        h, w = mask.shape[:2]
        return Box(0, 0, w, h)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return Box(x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def guess_category(garment: Image.Image, mask: np.ndarray | None = None) -> str:
    """Very rough tops/bottoms guess from the cut-out aspect ratio.

    Only used to pre-fill a UI field; the caller can always override it.
    """
    if mask is None:
        mask, _ = garment_cutout(garment)
    box = mask_bbox(mask)
    ratio = box.h / max(1, box.w)
    if ratio >= 2.2:
        return "one-pieces"
    if ratio >= 1.15:
        return "bottoms"
    return "tops"


# Ratios of face height below the chin, from standard figure proportions. The
# face box is the one landmark the CPU path finds reliably; everything else is a
# ratio off it. Heuristics with a visible error bar, not measurements of the
# person in the photo.
SHOULDER_BELOW_CHIN = 0.55
WAIST_BELOW_CHIN = 3.1
CROTCH_BELOW_CHIN = 4.6
KNEE_BELOW_CHIN = 6.5
ANKLE_BELOW_CHIN = 8.9


@dataclass
class BodyAnchors:
    """Where the body's landmarks are, in pixels, from the face box alone."""

    cx: float
    face: Box | None
    shoulder: float
    waist: float
    crotch: float
    knee: float
    ankle: float
    half_shoulder: float
    half_shoulder_wide: float
    width: int
    height: int


def _face_anchors(person: Image.Image) -> BodyAnchors:
    """Landmark rows for a standing person, from the largest face.

    Without a face the proportions fall back to fractions of the frame, which is
    only right for a full-body portrait; the caller is told which happened by
    ``face`` being None.
    """
    w, h = person.size
    faces = detect_faces(person)
    f = faces[0] if faces else None
    if f is not None:
        # A false positive here is not cosmetic: on VITON-HD image 00599_00 the
        # detector returns a 555x555 "face" over the crossed arms, which puts the
        # shoulder at row 1288 and the waist at row 2703 on a 1024-row photo. Every
        # anchor clamps to the last row, the torso quad collapses to a line, and the
        # garment is warped into a 3% patch on every garment tried (measured
        # 2026-12-12, 13 of 15 failures in the 252-cell sweep). A face that leaves
        # the body inside the frame is a face worth using; anything else falls
        # through to the silhouette.
        plausible = (
            f.h <= 0.45 * h and f.bottom < h and f.bottom + WAIST_BELOW_CHIN * f.h < 0.98 * h
        )
        if not plausible:
            f = None
    if f:
        chin, fh, cx = float(f.bottom), float(f.h), float(f.cx)
        return BodyAnchors(
            cx=cx,
            face=f,
            shoulder=chin + SHOULDER_BELOW_CHIN * fh,
            waist=chin + WAIST_BELOW_CHIN * fh,
            crotch=chin + CROTCH_BELOW_CHIN * fh,
            knee=chin + KNEE_BELOW_CHIN * fh,
            ankle=chin + ANKLE_BELOW_CHIN * fh,
            half_shoulder=1.42 * f.w,
            half_shoulder_wide=1.55 * f.w,
            width=w,
            height=h,
        )
    return BodyAnchors(
        cx=w / 2,
        face=None,
        shoulder=0.20 * h,
        waist=0.50 * h,
        crotch=0.58 * h,
        knee=0.80 * h,
        ankle=0.92 * h,
        half_shoulder=0.24 * w,
        half_shoulder_wide=0.26 * w,
        width=w,
        height=h,
    )


# The ratios above are a fallback, not the truth. Measured on
# examples/person_generated.png (1448 rows, person's own landmarks from MediaPipe
# Pose): the face box puts the ankle at row 1342 where the ankle is at 1224, so a
# trouser hem covered the shoes, and the knee at 1044 where the knee is at 960, so
# a one-piece hem stopped below the knee. Those two rows are the dress-hem and
# trouser-waistband failures. MediaPipe Pose is already a dependency of the
# licence-clean parser, so use the person's own landmarks when the model is
# installed and keep the ratios for when it is not.
_POSE: Any = None


def _pose_impl() -> Any:
    global _POSE
    if _POSE is None:
        from .engines.seg_parser import PoseKeypoints

        _POSE = PoseKeypoints()
    return _POSE


# Why the last pose attempt produced nothing, as a short code rather than an
# exception, so a public status route can say which route placed a garment
# without leaking internals. Measured cause of the 19 Dec live failure: the demo
# box had mediapipe installed and no model assets, the exception was swallowed,
# and every render silently used the face ratios.
LAST_POSE_ERROR: str | None = None


def pose_rows(person: Image.Image) -> dict[str, float]:
    """Landmark rows in pixels from MediaPipe Pose, or {} when it cannot run.

    An optional model must never fail a render: any failure here, including the
    model not being installed, returns {} and the caller keeps the face ratios.
    """
    global LAST_POSE_ERROR
    try:
        keypoints = _pose_impl().keypoints(to_np(person))
        LAST_POSE_ERROR = None
    except Exception as exc:  # noqa: BLE001 - see the docstring
        message = str(exc)
        LAST_POSE_ERROR = (
            "model_missing" if ("No such file" in message or "not found" in message) else "error"
        )
        return {}
    height = float(person.size[1])
    rows = {name: float(xy[1]) * height for name, xy in keypoints.items()}
    needed = ("left_hip", "right_hip", "left_ankle", "right_ankle")
    if not all(name in rows for name in needed):
        return {}
    return rows


def _anchored_from_pose(a: BodyAnchors, rows: dict[str, float]) -> BodyAnchors:
    """Replace the face-ratio rows with the person's own landmarks.

    Hips and ankles are measured; the waist band, crotch and knee are placed off
    the hip-to-ankle span, which is the segment those garments cover. The
    horizontal geometry (cx, shoulder width) is untouched, so tops render as they
    did.
    """
    hip = (rows["left_hip"] + rows["right_hip"]) / 2.0
    ankle = (rows["left_ankle"] + rows["right_ankle"]) / 2.0
    span = ankle - hip
    if not (0 < hip < ankle <= a.height) or span < 0.15 * a.height:
        return a
    if "left_shoulder" in rows and "right_shoulder" in rows:
        a.shoulder = (rows["left_shoulder"] + rows["right_shoulder"]) / 2.0
    a.waist = hip - 0.08 * span
    a.crotch = hip + 0.10 * span
    a.knee = hip + 0.50 * span
    a.ankle = ankle
    return a


def body_anchors(person: Image.Image) -> BodyAnchors:
    """Where this person's body is: pose landmarks when available, else ratios."""
    anchors = _face_anchors(person)
    rows = pose_rows(person)
    return _anchored_from_pose(anchors, rows) if rows else anchors


@dataclass
class Band:
    """One piece of a garment: a source slice of the crop and the quad it fills."""

    dst: np.ndarray  # 4x2 float32, TL TR BR BL
    src_top: float  # fraction of the crop's height
    src_bottom: float


@dataclass
class Placement:
    bands: list[Band]
    overall: np.ndarray  # 4x2 quad covering every band, TL TR BR BL
    anchors: BodyAnchors
    category: str

    @property
    def top(self) -> float:
        return float(self.overall[:, 1].min())

    @property
    def bottom(self) -> float:
        return float(self.overall[:, 1].max())


def garment_crotch_fraction(alpha: np.ndarray, default: float = 0.34) -> float:
    """Row where a pair of trousers splits into two legs, as a fraction of height.

    A flat-lay trouser photo carries its own crotch height, and matching that row
    to the body's crotch is what keeps the seat from flattening. Falls back to the
    measured average of the example set when the cut-out never splits (a skirt, a
    garment on a model).
    """
    binary = (alpha > 8).astype(np.uint8)
    h = binary.shape[0]
    if h < 10:
        return default

    def runs(row: np.ndarray) -> int:
        return int(np.sum(np.diff(np.r_[0, row, 0]) == 1))

    for y in range(h):
        if runs(binary[y]) >= 2 and all(runs(binary[yy]) >= 2 for yy in range(y, min(h, y + 15))):
            return y / h
    return default


def _quad(cx: float, top: float, bottom: float, half_top: float, half_bottom: float) -> np.ndarray:
    return np.array(
        [
            [cx - half_top, top],
            [cx + half_top, top],
            [cx + half_bottom, bottom],
            [cx - half_bottom, bottom],
        ],
        dtype=np.float32,
    )


def garment_placement(
    person: Image.Image,
    category: str,
    crotch_fraction: float | None = None,
) -> Placement:
    """Where a garment lands on this person, as one or two bands.

    Tops sit between the collar and the hip, one band. A one-piece runs from the
    shoulder to the knee, one band. Trousers are two bands with the garment's own
    crotch row pinned to the body's crotch: without that, fitting a full-length
    trouser to a shorter trapezoid squeezes the seat and stops the cuffs at the
    calf, which is what the first renders did.
    """
    a = body_anchors(person)
    h = a.height

    def clip_y(y: float) -> float:
        return float(np.clip(y, 0, h - 2))

    if category == "bottoms":
        half_top = 1.30 * (a.half_shoulder / 1.42)
        half_bottom = half_top * 0.86
        top = clip_y(a.waist)
        bottom = clip_y(max(a.ankle, top + 8))
        crotch = clip_y(min(max(a.crotch, top + 4), bottom - 4))
        cf = 0.34 if crotch_fraction is None else float(np.clip(crotch_fraction, 0.12, 0.6))
        upper = Band(
            dst=_quad(a.cx, top, crotch, half_top, half_top * 0.96), src_top=0.0, src_bottom=cf
        )
        lower = Band(
            dst=_quad(a.cx, crotch, bottom, half_top * 0.96, half_bottom),
            src_top=cf,
            src_bottom=1.0,
        )
        overall = _quad(a.cx, top, bottom, half_top, half_bottom)
        return Placement([upper, lower], overall, a, category)

    if category == "one-pieces":
        top = clip_y(a.shoulder)
        bottom = clip_y(max(a.knee, top + 8))
        half_top = a.half_shoulder
        half_bottom = half_top * 0.80
        band = Band(
            dst=_quad(a.cx, top, bottom, half_top, half_bottom), src_top=0.0, src_bottom=1.0
        )
        return Placement([band], band.dst.copy(), a, category)

    # tops: collar to hip, as before, because these renders already landed right
    if a.face:
        top = clip_y(a.face.bottom + 0.38 * a.face.h)
        bottom = clip_y(a.face.bottom + 4.1 * a.face.h)
    else:
        top, bottom = clip_y(0.20 * h), clip_y(0.62 * h)
    # The shoulder line, not a wider span: widening to 1.55 x face width covers
    # more of the person's own sleeve, but it also stretches the garment past the
    # body and drops the output sharpness under the flat-output guard on a plain
    # test frame. Measured, kept out, and written down rather than tuned around.
    half_top = a.half_shoulder
    half_bottom = half_top * 0.86
    band = Band(dst=_quad(a.cx, top, bottom, half_top, half_bottom), src_top=0.0, src_bottom=1.0)
    return Placement([band], band.dst.copy(), a, category)


def warp_garment(crop: np.ndarray, placement: Placement, out_size: tuple[int, int]) -> np.ndarray:
    """Warp a garment crop into its placement with one continuous row-wise map.

    The source row is a piecewise interpolation through the band knots and the
    horizontal extent is interpolated per row, so a trouser's own crotch row lands
    on the body's crotch without the seam two separate perspective warps leave at
    the join. Rows outside the placement stay fully transparent.
    """
    pw, ph = out_size
    gh, gw = crop.shape[:2]
    top = float(placement.top)
    bottom = float(placement.bottom)
    first = int(max(0, round(top)))
    last = int(min(ph - 1, round(bottom)))
    rows = np.arange(first, last + 1)
    if len(rows) < 4 or gh < 4 or gw < 4:
        return np.zeros((ph, pw, 4), np.uint8)
    span = max(1.0, bottom - top)
    t = (rows - top) / span

    knot_t = [0.0]
    knot_s = [0.0]
    for band in placement.bands[1:]:
        knot_t.append(float((float(np.min(band.dst[:, 1])) - top) / span))
        knot_s.append(float(band.src_top))
    knot_t.append(1.0)
    knot_s.append(1.0)
    src_frac = np.interp(t, knot_t, knot_s)

    knot_hw_t: list[float] = []
    knot_hw: list[float] = []
    for band in placement.bands:
        half_top = float((band.dst[1, 0] - band.dst[0, 0]) / 2)
        half_bottom = float((band.dst[2, 0] - band.dst[3, 0]) / 2)
        knot_hw_t += [
            float((float(np.min(band.dst[:, 1])) - top) / span),
            float((float(np.max(band.dst[:, 1])) - top) / span),
        ]
        knot_hw += [half_top, half_bottom]
    half = np.interp(t, knot_hw_t, knot_hw)

    xs = np.arange(pw, dtype=np.float32)
    left = placement.anchors.cx - half
    right = placement.anchors.cx + half
    src_x = (xs[None, :] - left[:, None]) / np.maximum(1e-6, (right - left)[:, None]) * (gw - 1)
    map_x = np.full((ph, pw), -1.0, np.float32)
    map_y = np.full((ph, pw), -1.0, np.float32)
    map_x[rows] = src_x.astype(np.float32)
    map_y[rows] = (src_frac * (gh - 1)).astype(np.float32)[:, None]
    warped: np.ndarray = cv2.remap(
        crop,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped


def torso_quad(person: Image.Image, category: str, aspect: float | None = None) -> np.ndarray:
    """Four points (TL, TR, BR, BL) where a garment should land.

    Anchored on the largest face when one is found, otherwise on a centred
    portrait assumption. ``aspect`` (garment height / width) keeps the garment's
    own proportions instead of stretching it to a fixed drop. Heuristic by
    design; the composite engine is a baseline, not the quality path.
    """
    # One placement, used by the engine and by the metric that scores it: if these
    # two disagree, the colour measurement is taken over the wrong pixels.
    return garment_placement(person, category).overall
