"""
fit.py - advisory size/fit estimate from body measurements and a size chart.

IMPORTANT: this is a *separate advisory layer*. It does not condition the
generative model (the try-on image does not change with size). It tells the
user how the garment is expected to fit, with an explicit uncertainty margin.

Convention (avoid the classic ambiguity): all numbers are CIRCUMFERENCES in cm.
  body    : measured body circumference
  garment : FINISHED garment circumference (brand size chart, not half-width)
ease = garment - body.

The ease bands below are common pattern-making rules of thumb for woven/knit
tops; they vary by fabric stretch and brand. They are defaults to be overridden
per brand, not constants of nature.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

LABELS = ["too_tight", "fitted", "regular", "relaxed", "oversized"]
# (lower bound of ease in cm for each label)
DEFAULT_BANDS = {
    "too_tight": -1e9,
    "fitted": 2.0,
    "regular": 8.0,
    "relaxed": 16.0,
    "oversized": 24.0,
}
TARGET_EASE = {"fitted": 5.0, "regular": 12.0, "relaxed": 20.0, "oversized": 30.0}
PRIMARY_DIMS = {"top": ["chest"], "bottom": ["waist", "hip"], "dress": ["chest", "waist", "hip"]}


def label_for(ease: float, bands: dict = DEFAULT_BANDS) -> str:
    lab = "too_tight"
    for name in LABELS:
        if ease >= bands[name]:
            lab = name
    return lab


@dataclass
class Measurements:
    chest: float | None = None
    waist: float | None = None
    hip: float | None = None
    sigma_cm: float = 2.0  # 1-sigma uncertainty: ~1-2 self-measured, larger if photo-estimated


@dataclass
class SizeFit:
    size: str
    ease_cm: dict
    label: str
    borderline: bool
    plausible_labels: list[str]
    warnings: list[str]


def assess_size(
    size: str,
    garment: dict,
    body: Measurements,
    category: str = "top",
    garment_sigma_cm: float = 1.0,
) -> SizeFit:
    sigma = hypot(body.sigma_cm, garment_sigma_cm)
    ease, labels, warnings = {}, [], []
    for dim in PRIMARY_DIMS[category]:
        b, g = getattr(body, dim), garment.get(dim)
        if b is None or g is None:
            warnings.append(f"missing {dim}: cannot assess")
            continue
        e = g - b
        ease[dim] = round(e, 1)
        labels.append(label_for(e))
        if e < 0:
            warnings.append(f"{dim}: garment smaller than body (ease {e:.1f} cm)")
    if not labels:
        return SizeFit(size, ease, "unknown", True, [], warnings)

    worst = min(labels, key=LABELS.index)  # tightest dimension decides
    lo = min(label_for(e - sigma) for e in ease.values())
    hi = min(label_for(e + sigma) for e in ease.values())
    plausible = sorted({lo, hi, worst}, key=LABELS.index)
    return SizeFit(size, ease, worst, len(plausible) > 1, plausible, warnings)


def recommend_size(
    size_chart: dict[str, dict],
    body: Measurements,
    intended: str = "regular",
    category: str = "top",
) -> dict:
    """Pick the size whose primary-dimension ease is closest to the intended fit."""
    target = TARGET_EASE[intended]
    fits = [assess_size(s, g, body, category) for s, g in size_chart.items()]
    scored = []
    for f in fits:
        if not f.ease_cm:
            continue
        # distance of the tightest dimension from target ease
        d = abs(min(f.ease_cm.values()) - target)
        scored.append((d, f))
    if not scored:
        return {"recommended": None, "fits": fits, "note": "insufficient measurements"}
    scored.sort(key=lambda t: t[0])
    best = scored[0][1]
    return {
        "recommended": best.size,
        "intended": intended,
        "fits": fits,
        "note": (
            "Advisory estimate with +/-"
            f"{hypot(body.sigma_cm, 1.0):.1f} cm uncertainty; does not change the generated image."
        ),
    }
