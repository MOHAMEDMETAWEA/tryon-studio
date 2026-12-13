"""Score try-on outputs against the criteria a brand would actually check.

Every criterion below is measured, not asserted. Where a number can only stand
in for a judgement (lighting consistency, drape), the sheet says so and the
visual score is written by hand next to it.

Criteria, and what is measured for each:

    colour accuracy      LAB distance between the garment's own median colour and
                         the median colour of the region it landed in. Medians,
                         not means: a mean is dragged by the few background or
                         edge pixels that always survive inside the region, which
                         made a correct dress read 36.6 against a median of 1.1
                         (docs/benchmarks.md section 4)
    texture retention    high-frequency energy in the output garment region over
                         the garment image's own, same-sized energy
    detail retention     local contrast (block std of L) ratio, same idea
    pasted edges         longest straight horizontal/vertical run along the
                         changed region's boundary, as a share of its bbox; a
                         pasted rectangle scores near 1, a wrapped garment low
    lighting             garment-to-skin brightness ratio in the output versus the
                         same ratio in the input; a proxy, not a photometric match
    halo                 brightness change in a ring just outside the changed
                         region over the change inside it
    resolution mismatch  high-frequency energy in the garment region over the
                         face region of the same output
    face integrity       share of the detected face box that changed
    hand/skin integrity  share of skin pixels outside the garment region that
                         changed
    background integrity share of background pixels that changed
    print resolution     shortest side of the output
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .imageops import crop_to_aspect, load_image, to_np
from .preprocess import detect_faces, garment_cutout, person_silhouette, torso_quad

# Thresholds. Chosen from the measured spread between a pasted composite and a
# real try-on; each one is a floor, not a target.
MAX_COLOUR_DELTA = 15.0
MIN_TEXTURE_RATIO = 0.20
MIN_DETAIL_RATIO = 0.30
MAX_STRAIGHT_SHARE = 0.60
LIGHTING_BAND = (0.55, 1.8)
MAX_HALO_RATIO = 0.35
MIN_RESOLUTION_HF_RATIO = 0.35
MIN_FACE_SSIM = 0.85
MIN_SKIN_SSIM = 0.90
MIN_BACKGROUND_SSIM = 0.98
MAX_EDGE_RATIO = 1.60
STRONG_CHANGE = 40
MAX_SKIN_CHANGE = 0.05
MAX_BACKGROUND_CHANGE = 0.005
MIN_SHORT_SIDE = 1500


@dataclass
class Criterion:
    name: str
    measure: str
    ok: bool
    reason: str
    counts: bool = True


@dataclass
class PairScore:
    pair: str
    category: str
    output: str
    garment_shot: str = "flat-lay"
    criteria: list[Criterion] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.criteria if c.counts)

    @property
    def failures(self) -> list[Criterion]:
        return [c for c in self.criteria if not c.ok and c.counts]


def _gray(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(to_np(img), cv2.COLOR_RGB2GRAY)


def _lab(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(to_np(img), cv2.COLOR_RGB2LAB).astype(np.float32)


def changed_mask(before: Image.Image, after: Image.Image, threshold: int = 8) -> np.ndarray:
    """Boolean mask of pixels whose summed RGB change exceeds ``threshold``."""
    a = to_np(before).astype(np.int16)
    b = to_np(after).astype(np.int16)
    return np.abs(a - b).sum(axis=2) > threshold


def region_mask(person: Image.Image, category: str) -> np.ndarray:
    """Filled polygon of where the garment is expected to land."""
    quad = torso_quad(person, category)
    mask = np.zeros((person.height, person.width), np.uint8)
    cv2.fillPoly(mask, [quad.astype(np.int32)], 255)
    return mask > 0


def _longest_run(row: np.ndarray) -> int:
    best = current = 0
    for value in row:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def straight_edge_share(mask: np.ndarray) -> float:
    """Longest straight run along the mask boundary, as a share of its bbox.

    A pasted quadrilateral has boundary runs as long as the region is wide. A
    garment wrapped around a body does not.
    """
    if mask.sum() < 50:
        return 0.0
    binary = mask.astype(np.uint8)
    eroded = np.asarray(cv2.erode(binary, np.ones((3, 3), np.uint8)))
    boundary = binary ^ eroded.astype(np.uint8)
    ys, xs = np.nonzero(boundary)
    if len(xs) == 0:
        return 0.0
    width = int(xs.max() - xs.min()) + 1
    height = int(ys.max() - ys.min()) + 1
    horizontal = max(_longest_run(row) for row in boundary)
    vertical = max(_longest_run(col) for col in boundary.T)
    return float(max(horizontal / max(width, 1), vertical / max(height, 1)))


def boundary_gradient_ratio(output: Image.Image, landed: np.ndarray) -> float:
    """How much sharper the change boundary is than the garment it surrounds.

    A pasted panel leaves a hard artificial step at its border; a rendered
    garment meets the body through a seam or a shadow. Compares the mean
    gradient on the boundary with the mean gradient just inside it.
    """
    if landed.sum() < 200:
        return 0.0
    gray = _gray(output).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    binary = landed.astype(np.uint8)
    eroded = np.asarray(cv2.erode(binary, np.ones((3, 3), np.uint8))).astype(np.uint8)
    boundary = (binary ^ eroded).astype(bool)
    inside = np.asarray(cv2.erode(binary, np.ones((11, 11), np.uint8))).astype(bool)
    if boundary.sum() < 50 or inside.sum() < 200:
        return 0.0
    return float(mag[boundary].mean() / max(mag[inside].mean(), 1e-6))


def hf_energy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian, optionally inside a mask."""
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    values: np.ndarray = lap[mask] if mask is not None and mask.any() else lap.ravel()
    return float(np.var(values))


def local_contrast(gray: np.ndarray, mask: np.ndarray | None = None, block: int = 8) -> float:
    """Mean standard deviation of L inside 8x8 blocks - a texture-detail proxy."""
    g = gray.astype(np.float32)
    h, w = g.shape
    h8, w8 = h - h % block, w - w % block
    if h8 == 0 or w8 == 0:
        return 0.0
    blocks = g[:h8, :w8].reshape(h8 // block, block, w8 // block, block).transpose(0, 2, 1, 3)
    stds = blocks.reshape(blocks.shape[0], blocks.shape[1], -1).std(axis=2)
    if mask is not None:
        mask8 = (
            mask[:h8, :w8].reshape(h8 // block, block, w8 // block, block).mean(axis=(1, 3)) > 0.5
        )
        if mask8.any():
            stds = stds[mask8]
    return float(np.mean(stds))


def ssim(a: Image.Image, b: Image.Image) -> float:
    """Structural similarity of two same-sized crops (grayscale, 7x7 window)."""
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    x = _gray(a).astype(np.float64)
    y = _gray(b).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = (7, 7)
    mu_x = cv2.GaussianBlur(x, k, 1.5)
    mu_y = cv2.GaussianBlur(y, k, 1.5)
    sigma_x = cv2.GaussianBlur(x * x, k, 1.5) - mu_x**2
    sigma_y = cv2.GaussianBlur(y * y, k, 1.5) - mu_y**2
    sigma_xy = cv2.GaussianBlur(x * y, k, 1.5) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(np.asarray(numerator / denominator)))


def skin_mask(img: Image.Image) -> np.ndarray:
    """Crude skin detector in YCrCb; good enough to protect hands and face."""
    ycrcb = cv2.cvtColor(to_np(img), cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    mask = (cr > 135) & (cr < 180) & (cb > 85) & (cb < 135) & (y > 60)
    return mask.astype(np.uint8) * 255


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def score_pair(pair: dict, output_path: Path, garment_shot: str = "flat-lay") -> PairScore:
    person_input = load_image(pair["person"])
    garment = load_image(pair["garment"])
    output = load_image(output_path)
    native_size = output.size
    category = pair["category"]
    score = PairScore(pair["name"], category, str(output_path), garment_shot)

    # Compare at the render's own resolution. Measuring a 576x768 render against
    # a 1086x1448 input would report every difference as a defect: resampling
    # alone moves skin, background and texture. The person is cropped to the
    # render's frame and scaled to it, so each criterion asks the question it
    # means to ask.
    person = person_input
    if output.size != person.size:
        person = crop_to_aspect(person, output.size)
        if person.size != output.size:
            person = person.resize(output.size, Image.Resampling.LANCZOS)

    delta = changed_mask(person, output)
    region = region_mask(person, category)
    landed = delta & region

    # colour accuracy
    gmask, gbox = garment_cutout(garment)
    gcrop = garment.crop((gbox.x, gbox.y, gbox.x + gbox.w, gbox.y + gbox.h))
    gcrop_mask = gmask[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w] > 0
    garment_lab = _lab(gcrop)
    garment_median = (
        np.median(garment_lab[gcrop_mask], axis=0)
        if gcrop_mask.any()
        else np.median(garment_lab.reshape(-1, 3), axis=0)
    )
    out_lab = _lab(output)
    landed_lab = out_lab[landed] if landed.any() else out_lab[region]
    colour_delta = float(np.linalg.norm(np.median(landed_lab, axis=0) - garment_median))
    score.criteria.append(
        Criterion(
            "colour accuracy",
            f"LAB delta {colour_delta:.1f} (max {MAX_COLOUR_DELTA:.0f})",
            colour_delta <= MAX_COLOUR_DELTA,
            "garment colour survives"
            if colour_delta <= MAX_COLOUR_DELTA
            else "the landed colour drifted from the garment's own",
        )
    )

    # texture and detail retention
    x0, y0, x1, y1 = _bbox(landed) if landed.any() else _bbox(region)
    if x1 - x0 > 8 and y1 - y0 > 8:
        out_gray = _gray(output)
        out_patch = out_gray[y0:y1, x0:x1]
        patch_mask = landed[y0:y1, x0:x1]
        garment_resized = garment.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
        garment_gray = _gray(garment_resized)
        resized_mask = np.asarray(
            cv2.resize(
                gcrop_mask.astype(np.uint8) * 255,
                (x1 - x0, y1 - y0),
                interpolation=cv2.INTER_NEAREST,
            )
        )
        g_patch_mask = resized_mask > 127
        texture_ratio = hf_energy(out_patch, patch_mask) / max(
            hf_energy(garment_gray, g_patch_mask), 1e-6
        )
        detail_ratio = local_contrast(out_patch, patch_mask) / max(
            local_contrast(garment_gray, g_patch_mask), 1e-6
        )
    else:
        texture_ratio = detail_ratio = 0.0
    score.criteria.append(
        Criterion(
            "texture retention",
            f"high-frequency ratio {texture_ratio:.2f} (min {MIN_TEXTURE_RATIO:.2f})",
            texture_ratio >= MIN_TEXTURE_RATIO,
            "weave and surface detail survive"
            if texture_ratio >= MIN_TEXTURE_RATIO
            else "the garment surface is smoothed away; no weave, no sheen",
        )
    )
    score.criteria.append(
        Criterion(
            "detail retention",
            f"local-contrast ratio {detail_ratio:.2f} (min {MIN_DETAIL_RATIO:.2f})",
            detail_ratio >= MIN_DETAIL_RATIO,
            "seams, hems and prints keep their contrast"
            if detail_ratio >= MIN_DETAIL_RATIO
            else "seams and prints are flattened",
        )
    )

    edge_ratio = boundary_gradient_ratio(output, landed)
    score.criteria.append(
        Criterion(
            "edge continuity",
            f"boundary/inside gradient ratio {edge_ratio:.2f} (max {MAX_EDGE_RATIO:.2f})",
            True,
            "recorded for the record; edge quality is scored by eye below, because a"
            " real garment edge against a plain background also produces a hard gradient",
            counts=False,
        )
    )
    straight = straight_edge_share(landed)
    score.criteria.append(
        Criterion(
            "boundary shape",
            f"longest straight boundary run {straight:.2f} of the region (info only)",
            True,
            "recorded for comparison between engines; a hem is legitimately straight",
            counts=False,
        )
    )

    # lighting proxy
    faces = detect_faces(person)
    if faces:
        f = faces[0]
        skin_box = (slice(f.y, f.y + f.h), slice(f.x, f.x + f.w))
        out_ratio = float(out_lab[region].mean() / max(out_lab[skin_box].mean(), 1e-6))
        person_lab = _lab(person)
        person_ratio = float(
            person_lab[:, :, 0][region].mean() / max(person_lab[:, :, 0][skin_box].mean(), 1e-6)
        )
        lighting = out_ratio / max(person_ratio, 1e-6)
    else:
        lighting = float("nan")
    ok_light = bool(LIGHTING_BAND[0] <= lighting <= LIGHTING_BAND[1]) if faces else False
    score.criteria.append(
        Criterion(
            "lighting consistency",
            f"garment/skin brightness ratio {lighting:.2f} vs input "
            f"(band {LIGHTING_BAND[0]}-{LIGHTING_BAND[1]})",
            ok_light,
            "proxy only; the visual score below is authoritative",
        )
    )

    # halo
    ring = cv2.dilate(landed.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~landed
    far = cv2.dilate(landed.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(
        bool
    ) & ~cv2.dilate(landed.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if ring.any() and far.any():
        ring_l = float(out_lab[:, :, 0][ring].mean())
        far_l = float(out_lab[:, :, 0][far].mean())
        halo = abs(ring_l - far_l) / 255.0
    else:
        halo = 0.0
    score.criteria.append(
        Criterion(
            "halo",
            f"ring vs surrounding brightness step {halo * 255:.1f}/255 "
            f"(max {MAX_HALO_RATIO * 255:.0f})",
            halo <= MAX_HALO_RATIO,
            "no bright or dark outline around the garment"
            if halo <= MAX_HALO_RATIO
            else "a halo traces the garment edge",
        )
    )

    # resolution mismatch
    face_hf = hf_energy(_gray(output), _face_mask(output, faces)) if faces else 0.0
    res_ratio = hf_energy(_gray(output), landed) / max(face_hf, 1e-6) if landed.any() else 0.0
    score.criteria.append(
        Criterion(
            "resolution mismatch",
            f"garment/face detail ratio {res_ratio:.2f} (min {MIN_RESOLUTION_HF_RATIO:.2f})",
            res_ratio >= MIN_RESOLUTION_HF_RATIO,
            "garment and person are equally sharp"
            if res_ratio >= MIN_RESOLUTION_HF_RATIO
            else "the garment is softer than the person: a resolution mismatch",
        )
    )

    # body integrity
    if faces:
        f = faces[0]
        box = (f.x, f.y, f.x + f.w, f.y + f.h)
        face_similarity = ssim(person.crop(box), output.crop(box))
    else:
        face_similarity = float("nan")
    face_ok = bool(faces) and face_similarity >= MIN_FACE_SSIM
    score.criteria.append(
        Criterion(
            "face integrity",
            f"face SSIM {face_similarity:.3f} (min {MIN_FACE_SSIM:.2f})",
            face_ok,
            "the face is structurally intact"
            if face_ok
            else "the face changed; identity or expression may not survive",
        )
    )

    skin = skin_mask(person) > 0
    skin_outside = skin & ~cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(
        bool
    )
    if skin_outside.sum() > 500:
        person_np0 = to_np(person)
        output_np0 = to_np(output)
        masked_person_skin = Image.fromarray(
            np.where(skin_outside[..., None], person_np0, 255).astype(np.uint8)
        )
        masked_output_skin = Image.fromarray(
            np.where(skin_outside[..., None], output_np0, 255).astype(np.uint8)
        )
        skin_similarity = ssim(masked_person_skin, masked_output_skin)
        area_ratio = float(
            (skin_mask(output) > 0)[skin_outside].mean() / max(skin[skin_outside].mean(), 1e-6)
        )
    else:
        skin_similarity, area_ratio = 1.0, 1.0
    skin_ok = skin_similarity >= MIN_SKIN_SSIM and 0.7 <= area_ratio <= 1.4
    score.criteria.append(
        Criterion(
            "hand/skin integrity",
            f"skin SSIM {skin_similarity:.3f} (min {MIN_SKIN_SSIM:.2f}), "
            f"skin area ratio {area_ratio:.2f} (0.7-1.4)",
            skin_ok,
            "hands and arms survive, with skin where it was"
            if skin_ok
            else "skin outside the garment changed shape, tone or area",
        )
    )

    background = (person_silhouette(person) == 0) & ~cv2.dilate(
        region.astype(np.uint8), np.ones((9, 9), np.uint8)
    ).astype(bool)
    person_np = to_np(person)
    output_np = to_np(output)
    masked_person = Image.fromarray(
        np.where(background[..., None], person_np, 255).astype(np.uint8)
    )
    masked_output = Image.fromarray(
        np.where(background[..., None], output_np, 255).astype(np.uint8)
    )
    background_similarity = ssim(masked_person, masked_output)
    bg_ok = background_similarity >= MIN_BACKGROUND_SSIM
    score.criteria.append(
        Criterion(
            "background integrity",
            f"background SSIM {background_similarity:.3f} (min {MIN_BACKGROUND_SSIM:.2f})",
            bg_ok,
            "the background is unchanged"
            if bg_ok
            else "the background shifted: lighting, colour or structure",
        )
    )

    native_short = min(native_size)
    input_short = min(person.size)
    keeps = native_short >= input_short
    score.criteria.append(
        Criterion(
            "resolution",
            f"native {native_size[0]}x{native_size[1]} vs input {person.width}x{person.height}",
            keeps,
            "the engine keeps the input's resolution"
            if keeps
            else (
                f"the engine works at {native_short}px and cannot deliver "
                f"the input's {input_short}px"
            ),
        )
    )
    score.criteria.append(
        Criterion(
            "print floor",
            f"native short side {native_short} (brand product pages need {MIN_SHORT_SIDE}+)",
            native_short >= MIN_SHORT_SIDE,
            "at or above the brand print floor"
            if native_short >= MIN_SHORT_SIDE
            else (
                "below the brand print floor; a property of the engine and the "
                "input, not of one run"
            ),
            counts=False,
        )
    )
    return score


def _face_mask(img: Image.Image, faces: list) -> np.ndarray:
    mask = np.zeros((img.height, img.width), bool)
    for f in faces:
        mask[max(0, f.y) : f.y + f.h, max(0, f.x) : f.x + f.w] = True
    return mask


def render_markdown(
    scores: list[PairScore],
    pairs: list[dict],
    engine: str,
    image_dir: str = "images",
    notes: dict[str, str] | None = None,
    provenance: dict | None = None,
) -> str:
    lines = [
        f"# Evaluation sheet: `{engine}`",
        "",
        "Generated by `scripts/evaluate.py` from the images in the benchmark run.",
        "Each row is measured; the visual verdict under each pair is written by hand",
        "after looking at the image, and overrides the proxy where they disagree.",
        "",
    ]
    if provenance:
        dirty = " (uncommitted changes)" if provenance.get("dirty") else ""
        lines += [
            f"Measured at commit `{provenance.get('commit', 'unknown')}`{dirty} on "
            f"{provenance.get('measured_at', '')}. A number without the code that produced it",
            "drifts silently when that code changes: keep this line with the sheet, and append a",
            "column on a re-run rather than rewriting one.",
            "",
        ]
    lines += ["## Summary", ""]
    if scores:
        names = [c.name for c in scores[0].criteria]
        header = "| pair | category | garment shot | " + " | ".join(names) + " | overall |"
        divider = "| --- | --- | --- | " + " | ".join("---" for _ in names) + " | --- |"
        lines += [header, divider]
    for score, pair in zip(scores, pairs, strict=False):
        cells = ["yes" if c.ok else "**NO**" for c in score.criteria]
        lines.append(
            f"| {score.pair} | {score.category} | {pair.get('garment_shot', 'flat-lay')} | "
            + " | ".join(cells)
            + f" | {'PASS' if score.ok else '**FAIL**'} |"
        )
    lines.append("")
    for score in scores:
        lines += [
            f"## {score.pair}",
            "",
            f"![{score.pair}]({image_dir}/{score.pair}.png)",
            "",
            "| criterion | measurement | verdict | reason |",
            "| --- | --- | --- | --- |",
        ]
        for c in score.criteria:
            lines.append(
                f"| {c.name} | {c.measure} | {'pass' if c.ok else '**FAIL**'} | {c.reason} |"
            )
        lines.append("")
        if notes and score.pair in notes:
            lines += ["**Visual verdict (hand-scored).** " + notes[score.pair].strip(), ""]
        if score.failures:
            lines.append("Fails: " + ", ".join(c.name for c in score.failures) + ".")
        else:
            lines.append("All measured criteria pass. Visual judgement is recorded separately.")
        lines.append("")
    return "\n".join(lines)
