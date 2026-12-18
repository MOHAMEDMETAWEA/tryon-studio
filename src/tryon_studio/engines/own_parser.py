"""Our own human-region stand-in for FASHN's bundled parser.

Why this file exists: the model behind ``fashn-human-parser`` is a fine-tune of
SegFormer whose licence is the NVIDIA Source Code License, and its own LICENSE
file says so in as many words. It ships as a hard dependency of the FASHN VTON
package and its weights are downloaded and loaded by ``TryOnPipeline`` on
construction, in the default path. That makes the default path unusable for a
commercial product.

The stand-in does two things:

* It answers the pipeline's parser calls with a label map built by our own
  code, from a plain background/foreground separation. No NVIDIA weights are
  downloaded, loaded or needed.
* It lets the engine run the FASHN pipeline with the parser package absent
  entirely: ``install_shim()`` puts a module with the same constants in
  ``sys.modules`` before ``fashn_vton`` is imported, so its
  ``from fashn_human_parser import ...`` line resolves to us.

The label ids below are the 18-class scheme the FASHN checkpoint was trained
against. They are a data contract with the model, not code we took from anyone.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import cv2
import numpy as np

IDS_TO_LABELS: dict[int, str] = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}
LABELS_TO_IDS: dict[str, int] = {v: k for k, v in IDS_TO_LABELS.items()}

CATEGORY_TO_BODY_COVERAGE: dict[str, str] = {
    "tops": "upper",
    "bottoms": "lower",
    "one-pieces": "full",
}

BODY_COVERAGE_TO_LABELS: dict[str, list[str]] = {
    "upper": ["top", "dress", "scarf"],
    "lower": ["skirt", "pants", "belt"],
    "full": ["top", "dress", "scarf", "skirt", "pants", "belt"],
}

IDENTITY_LABELS: list[str] = ["face", "hair", "jewelry", "bag", "glasses", "hat"]

# Which label a garment of each category is written as. A flat-lay or an
# on-model garment photo is one object, so one label is enough: the pipeline
# only asks "is this pixel part of the garment" and fills the rest with grey.
CATEGORY_TO_GARMENT_LABEL: dict[str, str] = {
    "tops": "top",
    "bottoms": "pants",
    "one-pieces": "dress",
}


def foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Separate a garment from a plain background, without a learned model.

    The same idea as the cut-out used elsewhere in this project: flood from the
    border colours, then take the largest interior blob. A product shot has a
    flat background, so this is reliable there; a busy background is refused
    rather than guessed at.
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("expected an HxWx3 RGB image")
    height, width = rgb.shape[:2]
    # Work on a downscaled copy for speed, then scale the mask back up.
    scale = min(1.0, 320.0 / max(height, width))
    small = cv2.resize(rgb, (max(1, int(width * scale)), max(1, int(height * scale))))
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]], axis=0).astype(
        np.int16
    )
    background = np.median(border, axis=0)
    distance = np.linalg.norm(small.astype(np.int16) - background, axis=2)
    mask = (distance > 18.0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        raise ValueError("no garment found against the background")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8)
    if mask.mean() < 0.01:
        raise ValueError("the garment is too small in the frame to cut out")
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


class OwnPersonParser:
    """Drop-in for ``FashnHumanParser`` that never loads NVIDIA weights.

    The pipeline calls ``predict`` on the person image and on the garment image.
    On the person image the answer is only used when masking is enabled, which
    this project does not do; on the garment image it is used for on-model
    garment photos, where ``category_hint`` tells us which garment label to
    write.
    """

    def __init__(self, device: str = "cpu", **_: Any) -> None:
        self.device = device
        self.category_hint: str | None = None

    def predict(self, image: np.ndarray) -> np.ndarray:
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        rgb = rgb[..., :3]
        try:
            mask = foreground_mask(rgb)
        except ValueError:
            # A person photo with a busy background lands here. Nothing needs
            # the person mask in this project, so an empty map is honest: it
            # says "no region identified" instead of inventing one.
            return np.zeros(rgb.shape[:2], dtype=np.uint8)
        label = LABELS_TO_IDS[CATEGORY_TO_GARMENT_LABEL.get(self.category_hint or "tops", "top")]
        return (mask.astype(np.uint8) * label).astype(np.uint8)


def build_shim_module(parser_class: type | None = None) -> types.ModuleType:
    """A module with the names ``fashn_vton`` imports from the parser package."""
    module = types.ModuleType("fashn_human_parser")
    attributes: dict[str, Any] = {
        "__doc__": "Stand-in for fashn-human-parser; see tryon_studio.engines.own_parser.",
        "__is_tryon_studio_shim__": True,
        "CATEGORY_TO_BODY_COVERAGE": CATEGORY_TO_BODY_COVERAGE,
        "BODY_COVERAGE_TO_LABELS": BODY_COVERAGE_TO_LABELS,
        "LABELS_TO_IDS": LABELS_TO_IDS,
        "IDS_TO_LABELS": IDS_TO_LABELS,
        "IDENTITY_LABELS": IDENTITY_LABELS,
        "FashnHumanParser": parser_class or OwnPersonParser,
    }
    for name, value in attributes.items():
        setattr(module, name, value)
    return module


def install_shim(parser_class: type | None = None) -> None:
    """Make ``import fashn_vton`` resolve its parser import to this module.

    Must run before ``fashn_vton`` is imported. Replacing the entry even when the
    real package is installed is the point: the licence problem is the weights
    being loaded at all, and they load on pipeline construction.
    """
    sys.modules["fashn_human_parser"] = build_shim_module(parser_class)
