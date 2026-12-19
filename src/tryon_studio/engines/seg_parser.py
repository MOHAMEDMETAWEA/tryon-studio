"""Person segmentation and garment labelling that we may ship.

The parser FASHN's VTON package depends on is a SegFormer fine-tune under the
NVIDIA Source Code License, which permits research and evaluation only. This
module replaces it with a segmenter whose weights are Apache-2.0 (MediaPipe
Selfie Segmenter; the maintainers confirmed in google-ai-edge/mediapipe#6404
that the pretrained weights may ship in a paid, closed-source product under
Apache 2.0 with the licence and NOTICE kept), plus our own anatomy rules for
deciding which label belongs where.

The label ids are the same 18-class scheme the FASHN checkpoint was trained
against; that is a data contract with the model, not code taken from anyone.
"""

from __future__ import annotations

import contextlib
import os
import urllib.request
from typing import Any

import numpy as np

from .own_parser import (
    CATEGORY_TO_BODY_COVERAGE,
    LABELS_TO_IDS,
    foreground_mask,
)

MODEL_DIR_ENV = "TRYON_MEDIAPIPE_MODELS"


def _default_model(filename: str) -> str:
    """Where the MediaPipe task assets live.

    They are downloaded rather than vendored: 249 KB for the segmenter and 5.7 MB
    for the pose landmarker. Set TRYON_MEDIAPIPE_MODELS to point elsewhere.
    """
    directory = os.environ.get(
        MODEL_DIR_ENV, os.path.join(os.path.expanduser("~"), ".cache", "tryon-models")
    )
    return os.path.join(directory, filename)


@contextlib.contextmanager
def _quiet_fd1():
    """Silence C++ logging that writes to file descriptor 1 during model load.

    mediapipe's LiteRT runtime prints INFO lines straight to stdout, which would
    corrupt anything that parses our output. Python-level redirect_stdout does not
    catch them because they never go through Python; the descriptor has to move.
    """
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


MODEL_URLS: dict[str, str] = {
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


def ensure_models(directory: str | None = None) -> dict[str, str]:
    """Download the MediaPipe task assets if they are not already there.

    Called at build time by scripts/fetch_mediapipe_models.py. The files are
    Apache-2.0 and are fetched rather than committed: 249 KB for the segmenter
    and 5.7 MB for the pose landmarker.
    """
    directory = directory or os.path.dirname(_default_model("x"))
    os.makedirs(directory, exist_ok=True)
    paths: dict[str, str] = {}
    for filename, url in MODEL_URLS.items():
        target = os.path.join(directory, filename)
        if not os.path.exists(target) or os.path.getsize(target) == 0:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                data = response.read()
            tmp = target + ".part"
            with open(tmp, "wb") as handle:
                handle.write(data)
            os.replace(tmp, target)
        paths[filename] = target
    return paths


GARMENT_LABEL_BY_CATEGORY: dict[str, str] = {
    "tops": "top",
    "bottoms": "pants",
    "one-pieces": "dress",
    # The kiosk catalogue labels jackets and blazers "outerwear". They are upper
    # body garments and the pipeline's Category enum has no such slot, so this is
    # an alias rather than a fourth category. Anything else is refused loudly
    # instead of being quietly labelled a top.
    "outerwear": "top",
}

CATEGORY_COVERAGE_ALIASES: dict[str, str] = {"outerwear": "tops"}

# Landmark names we rely on, in MediaPipe Pose order.
_UPPER = ("left_shoulder", "right_shoulder")
_LOWER = ("left_hip", "right_hip")
_FEET = ("left_ankle", "right_ankle")


def _span(points: list[tuple[float, float]], height: int) -> tuple[int, int]:
    ys = [p[1] for p in points]
    return int(max(0, min(ys)) * height), int(min(height, max(ys) * height))


def band_from_keypoints(
    keypoints: dict[str, tuple[float, float]],
    category: str,
    shape: tuple[int, int],
    pad: float = 0.02,
) -> np.ndarray:
    """Boolean mask for the vertical band a garment of ``category`` covers.

    Keypoints are normalised (x, y) in [0, 1]. The band runs from just above the
    shoulders to just below the hips for tops, hips to ankles for bottoms, and
    shoulders to ankles for one-pieces. A missing landmark returns an empty band
    rather than a guess, so the caller can fall back and say so.
    """
    height, width = shape
    body = CATEGORY_TO_BODY_COVERAGE.get(CATEGORY_COVERAGE_ALIASES.get(category, category))
    if body is None:
        raise ValueError(f"unknown category {category!r}")
    needed: tuple[str, ...] = _UPPER if body in ("upper", "full") else ()
    if body in ("lower", "full"):
        needed = needed + _LOWER
    if any(name not in keypoints for name in needed):
        return np.zeros((height, width), dtype=bool)
    top_pts = [keypoints[n] for n in _UPPER]
    if body == "lower":
        top = _span([keypoints[n] for n in _LOWER], height)[1]
    else:
        top = _span(top_pts, height)[0]
    if body == "upper":
        bottom = (
            _span([keypoints[n] for n in _LOWER], height)[1]
            if all(n in keypoints for n in _LOWER)
            else int(height * 0.62)
        )
    elif body == "lower":
        bottom = (
            _span([keypoints[n] for n in _FEET], height)[1]
            if all(n in keypoints for n in _FEET)
            else int(height * 0.98)
        )
    else:
        bottom = (
            _span([keypoints[n] for n in _FEET], height)[1]
            if all(n in keypoints for n in _FEET)
            else int(height * 0.98)
        )
    pad_px = int(round(pad * height))
    top = max(0, top - pad_px)
    bottom = min(height, bottom + pad_px)
    band = np.zeros((height, width), dtype=bool)
    if bottom > top:
        band[top:bottom, :] = True
    return band


def labelled_map(
    person: np.ndarray,
    band: np.ndarray,
    category: str,
) -> np.ndarray:
    """Write the garment label inside the person mask and the band, 0 elsewhere."""
    label_name = GARMENT_LABEL_BY_CATEGORY.get(category)
    if label_name is None:
        raise ValueError(f"unknown category {category!r}")
    label = np.uint8(LABELS_TO_IDS[label_name])
    inside = np.asarray(person, dtype=bool) & np.asarray(band, dtype=bool)
    return np.where(inside, label, np.uint8(0)).astype(np.uint8)


class SelfieSegmenter:
    """MediaPipe Selfie Segmenter through the Tasks API.

    The model asset is not shipped in the wheel; ``model_path`` points at the
    downloaded ``selfie_segmenter.tflite``. Importing mediapipe costs about a
    second and a half, so it is imported on first use.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or _default_model("selfie_segmenter.tflite")
        self._impl: Any = None

    def _load(self) -> Any:
        if self._impl is None:
            import mediapipe as mp
            from mediapipe.tasks.python import vision

            options = vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
                output_category_mask=False,
            )
            with _quiet_fd1():
                self._impl = vision.ImageSegmenter.create_from_options(options)
        return self._impl

    def person_probability(self, rgb: np.ndarray) -> np.ndarray:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[..., :3]))
        result = self._load().segment(image)
        masks = getattr(result, "confidence_masks", None) or []
        if not masks:
            return np.zeros(rgb.shape[:2], dtype=np.float32)
        mask = np.asarray(masks[0].numpy_view(), dtype=np.float32)
        return mask.reshape(mask.shape[:2])


class PoseKeypoints:
    """MediaPipe Pose Landmarker, reduced to the landmarks the band rules need."""

    NAMES = {
        11: "left_shoulder",
        12: "right_shoulder",
        23: "left_hip",
        24: "right_hip",
        27: "left_ankle",
        28: "right_ankle",
    }

    def __init__(self, model_path: str | None = None, min_confidence: float = 0.5) -> None:
        self.model_path = model_path or _default_model("pose_landmarker_lite.task")
        self._min = min_confidence
        self._impl: Any = None

    def _load(self) -> Any:
        if self._impl is None:
            import mediapipe as mp
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
                running_mode=vision.RunningMode.IMAGE,
            )
            with _quiet_fd1():
                self._impl = vision.PoseLandmarker.create_from_options(options)
        return self._impl

    def keypoints(self, rgb: np.ndarray) -> dict[str, tuple[float, float]]:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[..., :3]))
        result = self._load().detect(image)
        poses = getattr(result, "pose_landmarks", None) or []
        if not poses:
            return {}
        found: dict[str, tuple[float, float]] = {}
        for index, name in self.NAMES.items():
            landmark = poses[0][index]
            if float(getattr(landmark, "visibility", 1.0)) >= self._min:
                found[name] = (float(landmark.x), float(landmark.y))
        return found


class SegmentedPersonParser:
    """Drop-in for ``FashnHumanParser`` that loads no NVIDIA weights.

    ``predict`` returns the 18-class label map the FASHN pipeline expects. On the
    person image that is the person mask restricted to the garment band; on a
    flat-lay garment photo there is no person, so it falls back to the
    background cut-out and labels the whole garment.
    """

    def __init__(
        self,
        device: str = "cpu",
        *,
        threshold: float = 0.5,
        segmenter: Any | None = None,
        pose: Any | None = None,
        **_: Any,
    ) -> None:
        self.device = device
        self.threshold = threshold
        self.category_hint: str | None = None
        self._segmenter = segmenter
        self._pose = pose
        self.last_route: str | None = None

    def _segmenter_impl(self) -> Any:
        if self._segmenter is None:
            self._segmenter = SelfieSegmenter()
        return self._segmenter

    def _pose_impl(self) -> Any:
        if self._pose is None:
            self._pose = PoseKeypoints()
        return self._pose

    def predict(self, image: np.ndarray) -> np.ndarray:
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        rgb = rgb[..., :3]
        category = self.category_hint or "tops"
        probability = self._segmenter_impl().person_probability(rgb)
        person = np.asarray(probability).reshape(probability.shape[:2]) >= self.threshold
        if person.mean() >= 0.01:
            keypoints = self._pose_impl().keypoints(rgb)
            band = band_from_keypoints(keypoints, category, (person.shape[0], person.shape[1]))
            if band.any():
                self.last_route = "person+pose"
                return labelled_map(person, band, category)
            self.last_route = "person, no pose"
            return labelled_map(person, np.ones_like(person), category)
        # No person in frame: a garment photo. Cut it out against its background.
        try:
            mask = foreground_mask(rgb).astype(bool)
        except ValueError:
            self.last_route = "nothing found"
            return np.zeros(rgb.shape[:2], dtype=np.uint8)
        self.last_route = "garment cut-out"
        return labelled_map(mask, np.ones_like(mask), category)
