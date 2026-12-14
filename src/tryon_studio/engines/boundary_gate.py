"""Two boundary checks for the masked one-piece path, and the re-roll loop around them.

Why two checks and not one: they fail for different reasons and will need to move
independently.

* ``warm_in_dark`` looks at the render. Skin or warm colour sitting inside the new
  garment is the hand-into-satin class - the person's hand, arm or neck merging
  into the fabric. It is measured on the output because the defect is a colour the
  output should not contain.
* ``garment_background_contrast`` looks at the input. When the clothes a person is
  already wearing are the same tone as the background, the masked path cannot see
  them, and pieces of the old outfit survive the render as blobs that read as holes
  or ghost sleeves. That defect is invisible on the output - on that input the old
  garment and the background are the same colour - so it has to be refused before a
  GPU second is spent.

The input rule is built and disabled: its threshold is not calibrated, and a
threshold picked from two photos is an anecdote. It stays off until the ten-photo
run sets it, and a test pins that it is off.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

# Skin or warm colour inside the dark garment, as a share of the garment's core.
# Today's evidence: worst clean render 0.0006, hand-merge 0.0629, so 0.005 sits ten
# times above the clean set and twelve times below the bad one.
WARM_IN_DARK_MAX = 0.005

# The input rule: share of the person's own torso-and-arm band that sits within
# CONTRAST_TOL of the background colour. Not calibrated, so not enabled.
CONTRAST_TOL = 12.0
INPUT_RULE: dict[str, Any] = {
    "enabled": False,
    "max_share_within_tol": None,
    "tol": CONTRAST_TOL,
    "reason": "threshold not calibrated; the ten-photo run sets it",
}

# What a shopper reads. A sentence they can act on, never an error code.
REFUSAL_PHOTO = (
    "We could not use this photo. The clothes the person is already wearing are almost "
    "the same tone as the background, so the new garment comes out with pieces of the old "
    "outfit still showing. Try a photo where the person's clothes stand out from the "
    "background, or one taken against a plain wall."
)
REFUSAL_RENDER = (
    "We could not make a clean render from this photo after four tries. The garment kept "
    "merging into the person's skin at the edges, most often where a hand or an arm "
    "crosses the body. Try a photo with a little space around the person and their arms "
    "away from the body."
)


def _as_array(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def _skin(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (cr > 133) & (cr < 183) & (cb > 77) & (cb < 130) & (y > 50)


def _garment_colour(garment: np.ndarray) -> np.ndarray:
    px = garment.reshape(-1, 3)
    px = px[np.linalg.norm(px - 245.0, axis=-1) > 40]  # drop a white flat-lay background
    if len(px) == 0:
        return np.array([32.0, 32.0, 32.0], dtype=np.float32)
    q = np.round(px / 8.0) * 8.0
    uniq, counts = np.unique(q, axis=0, return_counts=True)
    return uniq[counts.argmax()]


def warm_in_dark(render_path: Path | str, garment_path: Path | str) -> float:
    """Share of the new garment's core that is warm skin colour. Higher is worse."""
    out = _as_array(render_path)
    garment = _as_array(garment_path)
    d_new = np.linalg.norm(out - _garment_colour(garment), axis=-1)
    core = ndimage.binary_erosion(d_new < 30.0, np.ones((9, 9)))
    if core.sum() == 0:
        return 0.0
    r, g = out[..., 0], out[..., 1]
    warm = (r - g) > 18
    return float((core & warm).sum()) / float(core.sum())


def garment_background_contrast(person_path: Path | str) -> dict[str, float]:
    """How close the person's own clothes are to the background, in the band a
    one-piece has to replace. Reported as numbers only while the rule is disabled."""
    a = _as_array(person_path)
    h, w = a.shape[:2]
    border = np.concatenate(
        [
            a[0:4].reshape(-1, 3),
            a[-4:].reshape(-1, 3),
            a[:, 0:4].reshape(-1, 3),
            a[:, -4:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    band = np.zeros((h, w), bool)
    band[int(0.18 * h) : int(0.55 * h), int(0.18 * w) : int(0.82 * w)] = True
    d = np.linalg.norm(a - bg, axis=-1)
    within = (d < CONTRAST_TOL) & band
    return {
        "tol": CONTRAST_TOL,
        "share_within_tol": float(within.sum()) / float(band.sum()),
        "median_distance": float(np.median(d[band])),
    }


def photo_refused(person_path: Path | str) -> str | None:
    """The shopper-facing reason to refuse this photo before rendering, or None."""
    if not INPUT_RULE["enabled"]:
        return None
    stats = garment_background_contrast(person_path)
    limit = INPUT_RULE["max_share_within_tol"]
    if limit is not None and stats["share_within_tol"] > limit:
        return REFUSAL_PHOTO
    return None


@dataclass
class GateCounters:
    requests: int = 0
    renders: int = 0
    rerolls: int = 0
    refusals: int = 0

    @property
    def refusal_rate(self) -> float:
        """Share of requests that ended with no image. The number that says whether
        the gate is a safety feature or a product problem."""
        return self.refusals / self.requests if self.requests else 0.0

    def view(self) -> dict[str, float]:
        return {
            "requests": self.requests,
            "renders": self.renders,
            "rerolls": self.rerolls,
            "refusals": self.refusals,
            "refusal_rate": round(self.refusal_rate, 3),
        }


COUNTERS = GateCounters()


@dataclass
class GateResult:
    path: Path | None
    attempts: int
    seeds: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    refused: bool = False
    message: str | None = None


def render_checked(
    backend: Any,
    person: Path,
    garment: Path,
    category: str,
    photo_type: str,
    seeds: Sequence[int] = (42, 7, 1, 123),
) -> GateResult:
    """Render, check the boundaries, re-roll on a failure, refuse after the last seed.

    Three re-rolls and a refusal is four renders at most. Both the re-rolls and the
    refusals are counted, so the rate is reportable from the first day it runs.
    """
    COUNTERS.requests += 1
    reason = photo_refused(person)
    if reason is not None:
        COUNTERS.refusals += 1
        return GateResult(path=None, attempts=0, refused=True, message=reason)

    scores: list[float] = []
    used: list[int] = []
    for index, seed in enumerate(seeds):
        out = Path(backend.render(person, garment, category, photo_type, seed=seed))
        COUNTERS.renders += 1
        used.append(seed)
        score = warm_in_dark(out, garment)
        scores.append(score)
        if score <= WARM_IN_DARK_MAX:
            return GateResult(path=out, attempts=index + 1, seeds=used, scores=scores)
        if index + 1 < len(seeds):
            COUNTERS.rerolls += 1
    COUNTERS.refusals += 1
    return GateResult(
        path=None,
        attempts=len(used),
        seeds=used,
        scores=scores,
        refused=True,
        message=REFUSAL_RENDER,
    )
