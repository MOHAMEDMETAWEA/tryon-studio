"""Cheap, dependency-light image analysis used by the CPU engine.

Everything here runs in milliseconds on one core. Face detection uses the Haar
cascade that ships with OpenCV; garment cut-out uses a border flood fill. Both
are heuristics, and the code says so where it matters.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def torso_quad(person: Image.Image, category: str, aspect: float | None = None) -> np.ndarray:
    """Four points (TL, TR, BR, BL) where a garment should land.

    Anchored on the largest face when one is found, otherwise on a centred
    portrait assumption. ``aspect`` (garment height / width) keeps the garment's
    own proportions instead of stretching it to a fixed drop. Heuristic by
    design; the composite engine is a baseline, not the quality path.
    """
    w, h = person.size
    faces = detect_faces(person)
    if faces:
        f = faces[0]
        head_cx = f.cx
        shoulder_y = f.bottom + 0.55 * f.h
        half_shoulder = 1.42 * f.w
        if category == "tops":
            top_y = f.bottom + 0.38 * f.h
            bottom_y = f.bottom + 4.1 * f.h
        elif category == "bottoms":
            top_y, bottom_y = f.bottom + 3.1 * f.h, f.bottom + 6.9 * f.h
        else:
            top_y, bottom_y = shoulder_y, f.bottom + 6.6 * f.h
        half_bottom = half_shoulder * (0.86 if category == "tops" else 0.78)
    else:
        head_cx = w / 2
        if category == "tops":
            top_y, bottom_y = 0.20 * h, 0.62 * h
        elif category == "bottoms":
            top_y, bottom_y = 0.52 * h, 0.90 * h
        else:
            top_y, bottom_y = 0.20 * h, 0.88 * h
        half_shoulder = 0.24 * w
        half_bottom = 0.21 * w
    if aspect:
        # The garment's own height/width decides how far down it falls. Tops used
        # to be excluded and given a fixed drop instead, so a near-square flat-lay
        # shirt (aspect 0.96) was stretched into a 1.31 quad: its sleeves collapsed
        # inside the body outline and the wearer's own top showed at the shoulders.
        width = 2 * half_shoulder
        bottom_y = top_y + width * float(aspect) * 0.92
    top_y = float(np.clip(top_y, 0, h - 2))
    bottom_y = float(np.clip(bottom_y, top_y + 2, h))
    pts = np.array(
        [
            [head_cx - half_shoulder, top_y],
            [head_cx + half_shoulder, top_y],
            [head_cx + half_bottom, bottom_y],
            [head_cx - half_bottom, bottom_y],
        ],
        dtype=np.float32,
    )
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts
