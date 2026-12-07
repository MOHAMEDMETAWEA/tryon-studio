"""
tryon_studio/metrics.py
========================
Reference-free-ish quality metrics for virtual try-on outputs, built to drop
into tryon-studio (e.g. as src/tryon_studio/metrics.py, called from
scripts/evaluate.py and from the agent's verify step).

Metrics (each answers one concrete question):

  color        Did the garment's colour survive?        CIEDE2000 (+ dL, dC)
  preserve     Did we leave the rest of the person
               (face, hands, background) untouched?     masked SSIM
  semantic     Is it still the same garment?            DINOv2 cosine (optional)
  text         Did logos / printed text survive?        OCR token recall (optional)

Core dependencies : numpy, opencv-python, scikit-image, Pillow
Optional          : transformers + torch (semantic), rapidocr-onnxruntime
                    or pytesseract (text)

Honest limitations (read before trusting a number)
--------------------------------------------------
* The garment region in the OUTPUT is estimated as "pixels that changed vs the
  input person photo". If the person already wore a near-identical garment, or
  the engine altered the background, this estimate degrades. Pass an explicit
  `garment_mask` (e.g. from your parser) when you have one.
* Because only the largest changed region counts as garment, damage that is
  separate from it (face, hands, background) lowers the preservation score,
  but damage that touches or merges with the garment boundary (neck, cuffs)
  is absorbed into the mask and NOT caught. Supply a parser mask for that.
* Colour compares the MEDIAN Lab colour of the flat-lay vs the worn garment.
  Real lighting, folds and shadows shift this, so there is a noise floor:
  measure it on a few known-good renders before choosing a pass/fail threshold.
  Thresholds here are defaults to be calibrated, NOT validated constants.
* The semantic score compares a flat-lay to a worn garment, so its absolute
  value is not meaningful. Use it RELATIVELY (before/after a pipeline change).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage import color as skcolor
from skimage.metrics import structural_similarity

# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #


def load_rgb(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return skcolor.rgb2lab(rgb.astype(np.float32) / 255.0)


def _resize_like(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    h, w = ref.shape[:2]
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _largest_components(
    mask: np.ndarray, min_area_frac: float, max_components: int | None = None
) -> np.ndarray:
    """Keep connected components covering >= min_area_frac of the image,
    optionally only the `max_components` largest ones."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8
    )
    min_area = min_area_frac * mask.size
    comps = [
        (stats[i, cv2.CC_STAT_AREA], i)
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]
    comps.sort(reverse=True)
    if max_components is not None:
        comps = comps[:max_components]
    keep = np.zeros_like(mask, dtype=bool)
    for _, i in comps:
        keep = keep | (labels == i)
    return keep


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8) * 255
    h, w = m.shape
    flood = m.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = np.bitwise_or(m, holes)
    return np.asarray(filled) > 0


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.uint8), k) > 0


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def _bbox(mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    h, w = mask.shape
    return (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + pad + 1, w),
        min(int(ys.max()) + pad + 1, h),
    )


# --------------------------------------------------------------------------- #
# Region estimation
# --------------------------------------------------------------------------- #


def flatlay_mask(garment_rgb: np.ndarray, thr: float = 12.0) -> np.ndarray:
    """Foreground of a flat-lay garment photo on a plain background.

    Background colour = median of the image border (Lab). Pixels farther than
    `thr` (Lab Euclidean) from it are foreground. Assumes a plain background,
    which tryon-studio's README already states as a precondition.
    """
    lab = _to_lab(garment_rgb)
    b = 4
    border = np.concatenate(
        [
            lab[:b].reshape(-1, 3),
            lab[-b:].reshape(-1, 3),
            lab[:, :b].reshape(-1, 3),
            lab[:, -b:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    mask = dist > thr
    mask = (
        cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        > 0
    )
    mask = _largest_components(mask, 0.02)
    return _fill_holes(mask)


def changed_mask(
    person_rgb: np.ndarray,
    output_rgb: np.ndarray,
    thr: float = 14.0,
    max_components: int | None = 1,
) -> np.ndarray:
    """Estimate the garment region in the output as 'what changed vs the input'.

    Only the largest changed region is kept by default (a single top / dress).
    Stray changes elsewhere (e.g. a damaged face) are therefore NOT treated as
    garment, so they lower the preservation score instead of hiding in the mask.
    For multi-piece outfits pass max_components=2, or supply an explicit mask.
    """
    person = _resize_like(person_rgb, output_rgb)
    a = cv2.GaussianBlur(_to_lab(person), (0, 0), 1.5)
    b = cv2.GaussianBlur(_to_lab(output_rgb), (0, 0), 1.5)
    dist = np.linalg.norm(a - b, axis=2)
    mask = dist > thr
    mask = (
        cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )
    mask = (
        cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        > 0
    )
    mask = _largest_components(mask, 0.005, max_components)
    return _fill_holes(mask)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def garment_colour_mask(
    person_rgb: np.ndarray,
    output_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    base_mask: np.ndarray | None = None,
    thr: float = 14.0,
    tol: float = 30.0,
) -> np.ndarray:
    """The part of the changed region that actually looks like the garment.

    `changed_mask` answers "what changed". On a bottom worn with a top, the answer
    includes the tee (the model re-renders it) and some background, and a median
    over that mixture is a colour neither garment has - which is why the trousers
    scored 117 delta E while the render plainly showed charcoal trousers.

    This keeps the changed pixels whose colour in the output sits within `tol` LAB
    units of the garment's own median colour. Requiring only that a pixel "moved
    toward" the garment is not enough: a tee that darkened slightly qualifies, and
    then the mixture comes back.
    """
    person = _resize_like(person_rgb, output_rgb)
    base = base_mask if base_mask is not None else changed_mask(person, output_rgb, thr=thr)
    base = _resize_like(base.astype(np.uint8), output_rgb).astype(bool)
    g_mask = _erode(flatlay_mask(garment_rgb), 6)
    g_lab = _median_lab(garment_rgb, g_mask)
    if g_lab is None:
        return base
    b = _to_lab(output_rgb)
    d_out = np.linalg.norm(b - g_lab[None, None, :], axis=2)
    keep = base & (d_out < tol)
    keep = _largest_components(keep, 0.005, None)
    return _fill_holes(keep)


def _background_lab(rgb: np.ndarray, patch: int = 12) -> np.ndarray | None:
    """Median Lab of the four corner patches: the studio backdrop, not the person."""
    h, w = rgb.shape[:2]
    if h < 4 * patch or w < 4 * patch:
        return None
    corners = [
        rgb[:patch, :patch],
        rgb[:patch, -patch:],
        rgb[-patch:, :patch],
        rgb[-patch:, -patch:],
    ]
    samples = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0)
    lab = _to_lab(samples.reshape(1, -1, 3).astype(np.uint8)).reshape(-1, 3)
    return np.median(lab, axis=0)


def garment_colour_delta_de00(
    person_rgb: np.ndarray,
    output_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    category: str,
    thr: float = 14.0,
    bg_tol: float = 10.0,
    erode_px: int = 5,
) -> tuple[float, float, int]:
    """CIEDE2000 between the garment and the pixels it actually landed on.

    The region is what changed, kept only where the garment belongs (the torso
    quad for the category), with the studio backdrop removed and the mask
    boundary eroded away. Hair, floor and wall are what made the plain
    changed-mask number meaningless: the dress scored 48.9 while the render
    plainly showed a black satin dress, because the median was taken over hair,
    backdrop and satin highlights together.

    Returns (median per-pixel dE00, dE00 between the two medians, pixel count).
    """
    from PIL import Image as _Image

    from .preprocess import torso_quad

    person = _resize_like(person_rgb, output_rgb)
    changed = changed_mask(person, output_rgb, thr=thr)
    quad = torso_quad(_Image.fromarray(person.astype(np.uint8)), category)
    canvas = np.zeros(person.shape[:2], np.uint8)
    cv2.fillPoly(canvas, [quad.astype(np.int32)], 255)
    region = changed & (canvas > 0)

    out_lab = _to_lab(output_rgb).astype(np.float32)
    bg = _background_lab(person)
    if bg is not None:
        region &= np.linalg.norm(out_lab - bg[None, None, :], axis=2) > bg_tol
    if erode_px > 0:
        eroded = cv2.erode(region.astype(np.uint8), np.ones((erode_px * 2 + 1,) * 2, np.uint8)) > 0
        if eroded.sum() >= 200:
            region = eroded

    g_lab = garment_lab(garment_rgb)
    if g_lab is None or region.sum() < 200:
        return float("nan"), float("nan"), int(region.sum())

    landed = out_lab[region]
    per_pixel = skcolor.deltaE_ciede2000(landed, np.tile(g_lab, (landed.shape[0], 1)))
    median_pixel = float(np.median(per_pixel))
    med = np.median(landed, axis=0)
    between = float(skcolor.deltaE_ciede2000(med[None, :], g_lab[None, :])[0])
    return median_pixel, between, int(region.sum())


def garment_region_mask(
    person_rgb: np.ndarray,
    output_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    category: str,
    tol: float = 30.0,
) -> np.ndarray:
    """Where the garment should be, kept only where it looks like the garment.

    A diff-based mask cannot find a swap between two dark garments: charcoal
    trousers over dark blue jeans moves the median only a few LAB units, so almost
    nothing crosses the change threshold and the region shrinks to noise. This
    starts from the expected region for the category (the same quad the composite
    engine uses) and keeps the pixels whose output colour is within `tol` of the
    garment's own colour. No difference image is involved.
    """
    from PIL import Image

    from .preprocess import torso_quad

    person_img = Image.fromarray(_resize_like(person_rgb, output_rgb).astype(np.uint8))
    quad = torso_quad(person_img, category)
    canvas = np.zeros((person_img.height, person_img.width), np.uint8)
    cv2.fillPoly(canvas, [quad.astype(np.int32)], 255)
    region: np.ndarray = _resize_like(canvas, output_rgb) > 0

    g_lab = garment_lab(garment_rgb)
    if g_lab is None:
        return region
    d_out = np.linalg.norm(_to_lab(output_rgb) - g_lab[None, None, :], axis=2)
    keep = region & (d_out < tol)
    keep = _largest_components(keep, 0.005, None)
    return _fill_holes(keep)


def _median_lab(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if mask.sum() < 50:
        return None
    return np.median(_to_lab(rgb)[mask], axis=0)


def garment_lab(garment_rgb: np.ndarray) -> np.ndarray | None:
    """Median Lab colour of the garment, with a fallback for low-contrast shots.

    `flatlay_mask` needs the garment to differ from the background by more than
    12 Lab, which a white shirt on a white sweep does not. When the foreground
    mask comes back nearly empty the flat-lay is almost all garment anyway, so
    the central 70% is used instead. Returns None only when even that is empty.
    """
    mask = _erode(flatlay_mask(garment_rgb), 6)
    if mask.mean() >= 0.01:
        lab = _median_lab(garment_rgb, mask)
        if lab is not None:
            return lab
    h, w = garment_rgb.shape[:2]
    inner = np.zeros((h, w), bool)
    inner[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)] = True
    return _median_lab(garment_rgb, inner)


def classify_garment_color(lab: np.ndarray) -> str:
    """Coarse bucket, used only to report the hard cases separately."""
    L, a, b = (float(x) for x in lab)
    chroma = (a * a + b * b) ** 0.5
    if L > 85 and chroma < 12:
        return "white"
    if L < 22:
        return "black"
    if chroma < 10:
        return "gray"
    # warm, low-to-mid chroma, mid-high lightness: camel / beige / tan family
    if 8 < b < 40 and a > -2 and 45 < L < 80 and chroma < 38:
        return "camel_beige"
    return "other"


def color_metrics(garment_rgb: np.ndarray, output_rgb: np.ndarray, out_mask: np.ndarray) -> dict:
    o_mask = _erode(out_mask, 6)
    g_lab = garment_lab(garment_rgb)
    o_lab = _median_lab(output_rgb, o_mask)
    if g_lab is None or o_lab is None:
        return {"color_ok": False}
    de = float(skcolor.deltaE_ciede2000(g_lab[None, None, :], o_lab[None, None, :])[0, 0])
    c_g = float(np.hypot(g_lab[1], g_lab[2]))
    c_o = float(np.hypot(o_lab[1], o_lab[2]))
    return {
        "color_ok": True,
        "delta_e00": de,
        "delta_L": float(o_lab[0] - g_lab[0]),
        "delta_chroma": c_o - c_g,
        "garment_color_class": classify_garment_color(g_lab),
        "garment_lab": [float(x) for x in g_lab],
        "output_lab": [float(x) for x in o_lab],
    }


def preservation_ssim(
    person_rgb: np.ndarray, output_rgb: np.ndarray, out_mask: np.ndarray, margin: int = 15
) -> dict:
    """SSIM over everything OUTSIDE the garment region (face, hands, background)."""
    person = _resize_like(person_rgb, output_rgb)
    outside = ~_dilate(out_mask, margin)
    if outside.sum() < 500:
        return {"preserve_ok": False}
    ga = cv2.cvtColor(person, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2GRAY)
    _, ssim_map = structural_similarity(ga, gb, full=True, data_range=255)
    return {
        "preserve_ok": True,
        "preserve_ssim": float(ssim_map[outside].mean()),
        "outside_area_frac": float(outside.mean()),
    }


# ---- optional: semantic similarity (DINOv2) ------------------------------- #

_DINO: dict[str, Any] = {}


def _dino(model_name: str):
    if model_name not in _DINO:
        import torch  # noqa: WPS433
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).eval()
        _DINO[model_name] = (torch, proc, model)
    return _DINO[model_name]


def semantic_similarity(
    garment_rgb: np.ndarray,
    output_rgb: np.ndarray,
    out_mask: np.ndarray,
    model_name: str = "facebook/dinov2-small",
) -> dict:
    """Cosine similarity of DINOv2 CLS embeddings: flat-lay crop vs worn crop.

    Use RELATIVELY (compare two pipeline versions); the absolute value is not
    calibrated because a flat-lay and a worn garment differ geometrically.
    """
    try:
        torch, proc, model = _dino(model_name)
    except Exception as exc:  # noqa: BLE001 - any import failure means optional metric off
        return {"semantic_ok": False, "semantic_error": f"{type(exc).__name__}: {exc}"}

    g_box = _bbox(flatlay_mask(garment_rgb))
    o_box = _bbox(out_mask)
    if g_box is None or o_box is None:
        return {"semantic_ok": False, "semantic_error": "empty region"}

    def embed(img, box):
        x0, y0, x1, y1 = box
        crop = Image.fromarray(img[y0:y1, x0:x1])
        inputs = proc(images=crop, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(out, dim=-1)[0]

    sim = float((embed(garment_rgb, g_box) * embed(output_rgb, o_box)).sum())
    return {"semantic_ok": True, "semantic_cosine": sim, "semantic_model": model_name}


# ---- optional: logo / text survival (OCR) --------------------------------- #

_OCR: dict[str, Any] = {}


def _ocr_tokens(img: np.ndarray) -> list[str]:
    if "engine" not in _OCR:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR["engine"] = ("rapid", RapidOCR())
        except Exception:  # noqa: BLE001 - optional backend probe
            try:
                import pytesseract

                pytesseract.get_tesseract_version()
                _OCR["engine"] = ("tess", pytesseract)
            except Exception:  # noqa: BLE001 - optional backend probe
                _OCR["engine"] = (None, None)
    kind, eng = _OCR["engine"]
    if kind is None:
        raise RuntimeError("no OCR backend (install rapidocr-onnxruntime or tesseract)")
    if kind == "rapid":
        result, _ = eng(img[:, :, ::-1])  # RapidOCR expects BGR
        text = " ".join(r[1] for r in (result or []))
    else:
        text = eng.image_to_string(Image.fromarray(img))
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3]


def text_survival(
    garment_rgb: np.ndarray, output_rgb: np.ndarray, out_mask: np.ndarray, fuzz: float = 0.8
) -> dict:
    """Recall of garment text tokens found in the worn garment region."""
    try:
        g_box = _bbox(flatlay_mask(garment_rgb))
        o_box = _bbox(out_mask)
        if g_box is None or o_box is None:
            return {"text_ok": False, "text_error": "empty region"}
        gx0, gy0, gx1, gy1 = g_box
        ox0, oy0, ox1, oy1 = o_box
        g_tokens = set(_ocr_tokens(garment_rgb[gy0:gy1, gx0:gx1]))
        if not g_tokens:
            return {"text_ok": True, "text_has_text": False}
        o_tokens = set(_ocr_tokens(output_rgb[oy0:oy1, ox0:ox1]))
        hit = sum(
            1
            for t in g_tokens
            if any(difflib.SequenceMatcher(None, t, o).ratio() >= fuzz for o in o_tokens)
        )
        return {
            "text_ok": True,
            "text_has_text": True,
            "text_recall": hit / len(g_tokens),
            "text_tokens_expected": sorted(g_tokens),
        }
    except Exception as exc:  # noqa: BLE001 - OCR backends fail in many ways
        return {"text_ok": False, "text_error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


@dataclass
class Result:
    case_id: str
    metrics: dict = field(default_factory=dict)

    def flat(self) -> dict:
        out = {"case_id": self.case_id}
        for k, v in self.metrics.items():
            if isinstance(v, (list, dict)):
                continue
            out[k] = v
        return out


def evaluate_pair(
    person: str | Path | np.ndarray,
    garment: str | Path | np.ndarray,
    output: str | Path | np.ndarray,
    case_id: str = "case",
    garment_mask: np.ndarray | None = None,
    category: str | None = None,
    use_semantic: bool = False,
    use_text: bool = False,
    dino_model: str = "facebook/dinov2-small",
) -> Result:
    p = person if isinstance(person, np.ndarray) else load_rgb(person)
    g = garment if isinstance(garment, np.ndarray) else load_rgb(garment)
    o = output if isinstance(output, np.ndarray) else load_rgb(output)

    mask = garment_mask if garment_mask is not None else changed_mask(p, o)
    mask = _resize_like(mask.astype(np.uint8), o).astype(bool)

    m: dict = {
        "garment_region_frac": float(mask.mean()),
        "output_h": int(o.shape[0]),
        "output_w": int(o.shape[1]),
    }
    if mask.mean() < 0.005:
        m["region_ok"] = False  # engine returned ~input unchanged
        return Result(case_id, m)
    m["region_ok"] = True

    m.update(color_metrics(g, o, mask))

    # The pass/fail gate keeps using the changed region, so a threshold that was
    # tuned on it does not move under the tests. The refined number is reported
    # next to it: a region mask when the category is known (it does not need the
    # two garments to differ in colour), otherwise the changed-region subset that
    # actually looks like the garment.
    if category is not None:
        colour_mask = garment_region_mask(p, o, g, category)
    else:
        colour_mask = garment_colour_mask(p, o, g, mask)
    m["garment_colour_frac"] = float(colour_mask.mean())
    if colour_mask.sum() >= 50:
        refined = color_metrics(g, o, colour_mask)
        if "delta_e00" in refined:
            m["delta_e00_garment"] = refined["delta_e00"]
            m["garment_colour_ok"] = refined.get("color_ok", False)

    m.update(preservation_ssim(p, o, mask))
    if use_semantic:
        m.update(semantic_similarity(g, o, mask, dino_model))
    if use_text:
        m.update(text_survival(g, o, mask))
    return Result(case_id, m)


def passes(
    r: Result,
    max_delta_e: float = 12.0,
    min_preserve_ssim: float = 0.85,
    min_text_recall: float = 0.5,
) -> tuple[bool, list[str]]:
    """Gate for the agent's verify/retry step. Defaults are UNCALIBRATED."""
    m, why = r.metrics, []
    if not m.get("region_ok", False):
        why.append("garment region not found (output ~ unchanged?)")
    if m.get("color_ok") and m["delta_e00"] > max_delta_e:
        why.append(f"colour drift dE00={m['delta_e00']:.1f} > {max_delta_e}")
    if m.get("preserve_ok") and m["preserve_ssim"] < min_preserve_ssim:
        why.append(f"person not preserved ssim={m['preserve_ssim']:.2f}")
    if m.get("text_has_text") and m.get("text_recall", 1.0) < min_text_recall:
        why.append(f"text/logo lost recall={m['text_recall']:.2f}")
    return (not why), why


# --------------------------------------------------------------------------- #
# CLI: run a manifest, summarise, compare two runs (ablation)
# --------------------------------------------------------------------------- #

NUMERIC = [
    "delta_e00",
    "delta_L",
    "delta_chroma",
    "preserve_ssim",
    "semantic_cosine",
    "text_recall",
]


def _summarise(rows: list[dict]) -> dict:
    def stats(vals):
        vals = [v for v in vals if isinstance(v, (int, float))]
        if not vals:
            return None
        return {
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 4),
            "median": round(statistics.median(vals), 4),
            "worst": round(max(vals), 4),
        }

    summary = {k: stats([r.get(k) for r in rows]) for k in NUMERIC}
    by_class: dict[str, list[float]] = {}
    for r in rows:
        c, de = r.get("garment_color_class"), r.get("delta_e00")
        if c and isinstance(de, (int, float)):
            by_class.setdefault(c, []).append(de)
    summary["delta_e00_by_garment_color"] = {
        c: {"n": len(v), "median": round(statistics.median(v), 2)} for c, v in by_class.items()
    }
    return summary


def cmd_run(args) -> int:
    rows = []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            res = evaluate_pair(
                rec["person"],
                rec["garment"],
                rec["output"],
                case_id=rec.get("case_id") or Path(rec["output"]).stem,
                use_semantic=args.semantic,
                use_text=args.text,
            )
            ok, why = passes(res, args.max_de, args.min_ssim, args.min_text)
            row = res.flat()
            row["gate_pass"], row["gate_reasons"] = ok, "; ".join(why)
            rows.append(row)
            print(
                f"{row['case_id']:<28} pass={ok!s:<5} "
                f"dE={row.get('delta_e00', float('nan')):6.2f} "
                f"ssim={row.get('preserve_ssim', float('nan')):.3f} {'; '.join(why)}"
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = _summarise(rows)
    summary["gate_pass_rate"] = round(sum(r["gate_pass"] for r in rows) / max(len(rows), 1), 3)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    return 0


def cmd_compare(args) -> int:
    """Ablation table: mean metric per run + delta vs the first run (matched cases)."""
    runs = []
    for p in args.results:
        with open(p, newline="", encoding="utf-8") as f:
            runs.append({r["case_id"]: r for r in csv.DictReader(f)})
    common = set(runs[0]).intersection(*[set(r) for r in runs[1:]])
    print(f"matched cases: {len(common)}\n")
    print(f"{'metric':<18}" + "".join(f"{Path(p).parent.name[:14]:>16}" for p in args.results))
    for k in NUMERIC:
        means = []
        for r in runs:
            vals = [float(r[c][k]) for c in common if r[c].get(k) not in (None, "")]
            means.append(statistics.fmean(vals) if vals else float("nan"))
        base = means[0]
        cells = [f"{means[0]:16.3f}"] + [f"{m:8.3f}({m - base:+.3f})" for m in means[1:]]
        print(f"{k:<18}" + "".join(cells))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate a manifest CSV (case_id,person,garment,output)")
    r.add_argument("manifest")
    r.add_argument("--out", default="eval_out")
    r.add_argument(
        "--semantic", action="store_true", help="DINOv2 similarity (needs torch+transformers)"
    )
    r.add_argument("--text", action="store_true", help="OCR logo/text recall")
    r.add_argument("--max-de", type=float, default=12.0)
    r.add_argument("--min-ssim", type=float, default=0.85)
    r.add_argument("--min-text", type=float, default=0.5)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare results.csv files (first = baseline)")
    c.add_argument("results", nargs="+")
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
