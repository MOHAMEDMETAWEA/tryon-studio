"""Input handling: judge a photo before spending a render on it, then clean it up.

The sweep on 8 December 2026 found the two ways a real upload fails:

* a person photo the pipeline cannot read (hand at the chin, an upper-body crop),
* a garment the cut-out cannot separate (a white shirt on a white background was
  refused in 12 of 12 cells: the mask covered 4% of the garment box).

Both are cheap to detect *before* a render, and both are fixable automatically
often enough to be worth trying first. This module does that, and when it cannot
fix the photo it says so in Arabic, naming the problem and the fix, instead of
failing silently.

Nothing here is a quality claim. The thresholds are measured on the 12 real
VITON-HD photographs and the repository's garment inputs, and `scripts/check_inputs.py`
prints the table they were set from.
"""

from __future__ import annotations

import contextlib

import cv2
import numpy as np
from PIL import Image

from .preprocess import detect_faces, largest_component, mask_bbox, to_np

# ---------------------------------------------------------------------------
# Thresholds, and where each came from
# ---------------------------------------------------------------------------

MIN_SIDE = 512  # below this the photo is a warning; below HARD_MIN_SIDE it is refused
HARD_MIN_SIDE = 240  # measured: every 240p-upgraded photo still rendered and passed
BLUR_FLOOR = 60.0  # Laplacian variance on the real VITON-HD set: 120-600; blurred copies: 8-40
PERSON_MIN_FRAC = 0.05  # a person smaller than this in frame is a photo of a room
PERSON_MAX_FRAC = 0.98  # the silhouette filling the frame means the background is not separable
FULL_BODY_FRAC = 0.55  # silhouette height / frame height; below this the legs are cropped
BUSY_BORDER = 18.0  # std of the border in LAB; studio backdrops sit at 2-8
GARMENT_MIN_COVERAGE = 0.20  # of the garment's own box, the floor the engine already enforces


def _laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _border_std(rgb: np.ndarray) -> float:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    return float(border.std(axis=0).mean())


# ---------------------------------------------------------------------------
# Garment segmentation: several strategies, keep the most plausible mask
# ---------------------------------------------------------------------------


def _mask_alpha(garment: Image.Image) -> np.ndarray | None:
    if garment.mode not in ("RGBA", "LA"):
        return None
    alpha = np.asarray(garment.convert("RGBA"))[:, :, 3]
    return ((alpha > 16).astype(np.uint8) * 255) if alpha.min() < 250 else None


def _mask_border_colour(rgb: np.ndarray, tolerance: float) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    distance = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    mask = (distance > tolerance).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return largest_component(mask)


def _mask_otsu(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    distance = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    scaled = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)  # type: ignore[call-overload]
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return largest_component(mask)


def _mask_edges(rgb: np.ndarray) -> np.ndarray:
    """Fill the region inside the garment's own outline.

    A white shirt on a white backdrop has almost no colour edge, but it does have
    a shading edge: the outline shows up in the gradient even when the colour
    distance is flat. This is the strategy that rescues that case.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    sobel = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )
    scaled = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)  # type: ignore[call-overload]
    _, edges = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=3)
    filled = closed.copy()
    h, w = filled.shape
    flood = filled.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(filled, holes)
    return largest_component(filled)


def _mask_grabcut(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    # GrabCut is the slow strategy and the one that rescues a white garment on a
    # pale backdrop. Run it on a bounded copy: the mask is scaled back up, and the
    # coverage it reports is a ratio, so the measurement survives the shrink.
    work = rgb
    scale = 1.0
    if max(h, w) > 512:
        scale = 512 / max(h, w)
        work = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]
    pad_x, pad_y = max(2, w // 20), max(2, h // 20)
    rect = (pad_x, pad_y, w - 2 * pad_x, h - 2 * pad_y)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    mask = np.zeros((h, w), np.uint8)
    cv2.grabCut(work, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    out: np.ndarray = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(
        np.uint8
    )
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = largest_component(out)
    if scale != 1.0:
        out = cv2.resize(out, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return out


def _coverage(mask: np.ndarray) -> float:
    box = mask_bbox(mask)
    inside = mask[box.y : box.y + box.h, box.x : box.x + box.w] > 0
    return float(inside.mean()) if inside.size else 0.0


def _plausibility(mask: np.ndarray) -> float:
    """Score a mask without looking at the result: how much of its box it fills.

    A mask that fills its own box is a garment. A mask that fills 4% is a few
    specks of texture on a background it could not tell apart from the garment.
    """
    cov = _coverage(mask)
    if cov > 0.95:
        # A mask that fills its whole box found no background at all: it separated
        # nothing, it kept everything. Measured on a blank noise card: otsu reported
        # 100% coverage and the gate called it separable.
        return 0.05
    if cov < GARMENT_MIN_COVERAGE:
        return cov * 0.5  # legal, but only if nothing better exists
    return cov


def segment_garment(garment: Image.Image) -> tuple[np.ndarray, str, float]:
    """Return (mask, strategy name, box coverage) using the best strategy available."""
    rgb = to_np(garment.convert("RGB"))
    candidates: list[tuple[str, np.ndarray]] = []
    alpha = _mask_alpha(garment)
    if alpha is not None:
        candidates.append(("alpha", alpha))
    candidates.append(("border-colour", _mask_border_colour(rgb, 20.0)))
    candidates.append(("border-colour-tight", _mask_border_colour(rgb, 12.0)))
    candidates.append(("otsu", _mask_otsu(rgb)))
    candidates.append(("edges", _mask_edges(rgb)))
    with contextlib.suppress(cv2.error):
        candidates.append(("grabcut", _mask_grabcut(rgb)))
    best_name, best_mask = max(candidates, key=lambda c: _plausibility(c[1]))
    return best_mask, best_name, _coverage(best_mask)


# ---------------------------------------------------------------------------
# Person photo: judge it, then clean it up
# ---------------------------------------------------------------------------


def assess_person(person: Image.Image) -> dict:
    """Check a person photo before a render. Returns ok, checks and Arabic fixes."""
    rgb = to_np(person.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    checks: list[dict] = []

    def add(key: str, ok: bool, severity: str, arabic: str) -> None:
        checks.append({"key": key, "ok": ok, "severity": severity, "message": arabic})

    hard_small = min(w, h) < HARD_MIN_SIDE
    small = min(w, h) < MIN_SIDE
    add(
        "resolution",
        not small,
        "fail" if hard_small else ("warn" if small else "ok"),
        f"الصورة صغيرة ({w}×{h}). هنكبّرها، بس التفاصيل مش هتزيد. صوّرها تاني أو ابعت الأصل.",
    )

    blur = _laplacian_variance(gray)
    # Measured: photos blurred at sigma 0.5-3.0 still rendered and passed their own
    # checks, so blur is a warning with a fix, never a refusal. Refusing a photo that
    # would have worked is the failure mode the owner named: "everyone's photos are
    # not clean".
    add(
        "blur",
        blur >= BLUR_FLOOR,
        "ok" if blur >= BLUR_FLOOR else "warn",
        f"الصورة مش واضحة (حدة {blur:.0f} والحد الأدنى {BLUR_FLOOR:.0f}). "
        "ثبّت الإيد أو استند على حاجة وصوّر تاني.",
    )

    from .preprocess import person_silhouette

    sil = person_silhouette(person)
    frac = float((sil > 0).mean())
    # The silhouette is a border-colour trick, so noise, a busy room and a tight crop
    # all shrink it while the render still works (measured: 10 of 36 degraded photos
    # were refused on this check alone and every one of them rendered and passed).
    # It is therefore a warning, except when it finds nothing at all.
    person_ok = PERSON_MIN_FRAC <= frac <= PERSON_MAX_FRAC
    add(
        "person",
        person_ok,
        "fail" if frac < 0.01 else ("warn" if not person_ok else "ok"),
        "مش لاقي شخص واضح في الصورة. صوّر الشخص لوحده في نص الكادر."
        if frac < PERSON_MIN_FRAC
        else "الشخص مالي الكادر كله، فمش قادر أفصل الخلفية. ابعد خطوتين للخلف.",
    )

    box = mask_bbox(sil)
    body_frac = box.h / h
    add(
        "full-body",
        body_frac >= FULL_BODY_FRAC,
        "warn" if body_frac >= FULL_BODY_FRAC else "warn",
        f"الجسم مقصوص ({body_frac:.0%} من ارتفاع الصورة). الصورة تنفع للأجزاء العلوية بس؛ "
        "للبنطلون والفستان محتاجين صورة كاملة من الراس للرجل.",
    )

    faces = detect_faces(person)
    # Measured on a frame with two people: the composite dressed the left person and
    # left the right one untouched, and its own verification still said "pass". One
    # face per photo is a real requirement, so more than one is called out here.
    add(
        "one-person",
        len(faces) <= 1,
        "warn" if len(faces) <= 1 else "warn",
        f"فيه {len(faces)} وش في الصورة. النظام بيلبس شخص واحد بس، فالتاني هيفضل زي ما هو."
        if len(faces) > 1
        else "شخص واحد في الصورة.",
    )
    add(
        "face",
        bool(faces),
        "warn" if faces else "warn",
        "مش شايف وش واضح. لو الوش مش في الصورة النتيجة هتبقى غريبة."
        if not faces
        else "الوش اتعرّف عليه.",
    )

    busy = _border_std(rgb)
    add(
        "background",
        busy <= BUSY_BORDER,
        "warn" if busy <= BUSY_BORDER else "warn",
        f"الخلفية مش نضيفة (تشتت {busy:.0f}). صوّر قصاد حيطة سادة لو تقدر، أو كمّل وهنحاول نظّفها."
        if busy > BUSY_BORDER
        else "الخلفية نضيفة.",
    )

    blocking = [c for c in checks if c["severity"] == "fail"]
    return {"ok": not blocking, "checks": checks, "blocking": [c["key"] for c in blocking]}


def assess_garment(garment: Image.Image) -> dict:
    """Check a garment photo: resolution, blur, and whether it can be separated at all."""
    rgb = to_np(garment.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask, strategy, coverage = segment_garment(garment)
    blur = _laplacian_variance(gray)
    checks = [
        {
            "key": "separable",
            "ok": GARMENT_MIN_COVERAGE <= coverage <= 0.95,
            "severity": "ok" if GARMENT_MIN_COVERAGE <= coverage <= 0.95 else "fail",
            "message": (
                f"القطعة اتفصلت عن الخلفية ({coverage:.0%} من مساحتها، بطريقة {strategy})."
                if GARMENT_MIN_COVERAGE <= coverage <= 0.95
                else (
                    f"مش قادر أفصل القطعة عن الخلفية ({coverage:.0%} بس). "
                    "صوّرها على خلفية غامقة أو لون مختلف."
                )
            ),
        },
        {
            "key": "resolution",
            "ok": min(w, h) >= MIN_SIDE,
            "severity": (
                "fail" if min(w, h) < HARD_MIN_SIDE else ("warn" if min(w, h) < MIN_SIDE else "ok")
            ),
            "message": f"صورة القطعة صغيرة ({w}×{h}). محتاجين 512 على الأقل.",
        },
        {
            "key": "blur",
            "ok": blur >= BLUR_FLOOR,
            "severity": "ok" if blur >= BLUR_FLOOR else "warn",
            "message": f"صورة القطعة مش واضحة (حدة {blur:.0f}).",
        },
    ]
    blocking = [c for c in checks if c["severity"] == "fail"]
    return {
        "ok": not blocking,
        "checks": checks,
        "blocking": [c["key"] for c in blocking],
        "strategy": strategy,
        "coverage": round(coverage, 4),
    }


def normalise_lighting(img: Image.Image) -> Image.Image:
    """CLAHE on the L channel: lifts a phone photo taken in a dim room without clipping."""
    rgb = to_np(img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def autocrop_person(person: Image.Image, margin: float = 0.08) -> Image.Image:
    """Crop to the person with a margin, so a photo of a room becomes a photo of a person."""
    from .preprocess import person_silhouette

    sil = person_silhouette(person)
    box = mask_bbox(sil)
    w, h = person.size
    mx, my = int(box.w * margin), int(box.h * margin)
    x0, y0 = max(0, box.x - mx), max(0, box.y - my)
    x1, y1 = min(w, box.x + box.w + mx), min(h, box.y + box.h + my)
    if (x1 - x0) < 0.6 * w and (y1 - y0) < 0.9 * h:
        return person.crop((x0, y0, x1, y1))
    return person


def upscale_if_small(img: Image.Image, target: int = 768) -> Image.Image:
    w, h = img.size
    if min(w, h) >= target:
        return img
    scale = target / min(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)


def prepare_person(person: Image.Image, lighting: bool = False) -> tuple[Image.Image, list[str]]:
    """The automatic fixes, in the order that keeps the most information.

    Lighting is off by default because it was measured and did not earn its place:
    across six degraded photographs it moved the torso delta by 2-12 units and the
    coverage by under 0.01, while on a noisy photo it took the sharpness metric from
    4,247 to 21,006 - it amplified the noise it was supposed to help with
    (`docs/prep-and-people-20261208.md`). The crop and the upscale did earn theirs:
    the upscale is what moved a 25%-cropped photo from `unverified` to `pass`.
    """
    steps: list[str] = []
    out = person.convert("RGB")
    cropped = autocrop_person(out)
    if cropped.size != out.size:
        steps.append("autocrop")
        out = cropped
    upscaled = upscale_if_small(out)
    if upscaled.size != out.size:
        steps.append("upscale")
        out = upscaled
    if lighting:
        out = normalise_lighting(out)
        steps.append("lighting")
    return out, steps


def prepare_garment(garment: Image.Image) -> tuple[Image.Image, list[str]]:
    """Crop to the garment and put it on a flat white card, which the engine reads best."""
    steps: list[str] = []
    mask, strategy, _ = segment_garment(garment)
    box = mask_bbox(mask)
    rgb = to_np(garment.convert("RGB"))
    h, w = rgb.shape[:2]
    mx, my = int(box.w * 0.04), int(box.h * 0.04)
    x0, y0 = max(0, box.x - mx), max(0, box.y - my)
    x1, y1 = min(w, box.x + box.w + mx), min(h, box.y + box.h + my)
    crop = rgb[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    if crop.size:
        steps.append("autocrop")
        card = np.full_like(crop, 255)
        card[crop_mask > 0] = crop[crop_mask > 0]
        out = Image.fromarray(card)
        steps.append(f"cutout:{strategy}")
    else:
        out = garment.convert("RGB")
    upscaled = upscale_if_small(out)
    if upscaled.size != out.size:
        steps.append("upscale")
        out = upscaled
    return out, steps
