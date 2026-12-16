"""CPU baseline engine: cut out, warp, blend, colour match, paste the face back.

No model weights, no GPU, milliseconds per image. The result reads as a
composite rather than a photograph, and the README says so. Its job is to make
the whole product work end to end on free hardware, and to be the fallback when
no GPU is around.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from PIL import Image

from ..contracts import TryOnRequest, TryOnResult
from ..imageops import to_np, to_pil
from ..postprocess import (
    bleed_edges,
    colour_match,
    fade_own_top,
    finish,
    paste_face,
    shade_like_person,
)
from ..preprocess import (
    Box,
    detect_faces,
    garment_crotch_fraction,
    garment_cutout,
    garment_placement,
    person_silhouette,
    warp_garment,
)
from .base import EngineFailed

# The cut-out has to cover this much of the detected garment box. A white
# garment on a white or pale background has no colour edge to find, and the
# warp then blends almost nothing: the old code returned the person unchanged
# and recorded it as a result. Measured on the six example garments: the
# separable ones sit at 47-58% of the box, the white shirt on a pale gradient
# at 4%.
MASK_MIN_BOX_COVERAGE = 0.20


def _background_corner(rgb: np.ndarray, mask: np.ndarray) -> bool:
    """Detect a block of source backdrop that the cut-out would actually paste."""
    # Measure backdrop-coloured pixels carried in two adjacent straight source
    # borders and the square inside their corner. A high-coverage garment alone
    # does not trigger this: both wall edges and the corner must survive masking.
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    active = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST) > 127
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    backdrop = np.linalg.norm(lab - np.median(border, axis=0), axis=2) <= 12
    kept = active & backdrop
    for corner in (kept, kept[::-1, :], kept[:, ::-1], kept[::-1, ::-1]):
        if (
            float(corner[0, :64].mean()) >= 0.90
            and float(corner[:64, 0].mean()) >= 0.90
            and float(corner[:24, :24].mean()) >= 0.85
        ):
            return True
    return False


def _upper_face(person: Image.Image, full_frame_face: Box | None) -> Box | None:
    if full_frame_face is not None and full_frame_face.bottom <= person.height * 0.44:
        return full_frame_face
    # A second look at the upper half keeps lower-body false detections out of
    # the exclusion mask without changing how the garment is placed.
    upper = person.crop((0, 0, person.width, round(person.height * 0.50)))
    return next((face for face in detect_faces(upper) if face.h <= person.height * 0.35), None)


def _check_composition(
    composed: np.ndarray,
    base: np.ndarray,
    alpha: np.ndarray,
    face: Box | None,
    top: float,
    bottom: float,
) -> None:
    h, w = alpha.shape
    # Count pixels that visibly changed AND carry the warped garment. An input
    # pose never triggers this check on its own. The inner face and the strip
    # just under the chin exclude most shoulder pixels and the clothing collar.
    changed = (np.max(np.abs(composed - base), axis=2) >= 18) & (alpha >= 0.5)
    if face is not None:
        x0, x1 = max(0, int(face.cx - 0.28 * face.w)), min(w, int(face.cx + 0.28 * face.w))
        y0 = max(0, face.y + round(0.25 * face.h))
        y1 = min(h, face.bottom + round(0.16 * face.h))
        protected = changed[y0:y1, x0:x1]
        if protected.size and float(protected.mean()) >= 0.16:
            raise EngineFailed("the composed garment covers the face or neck")
    # Degenerate placement is an output-area test, not a requirement to detect
    # a face. It also keeps the geometric fallback usable on clean crops.
    if bottom - top < 0.08 * h or float((alpha >= 0.5).mean()) < 0.012:
        raise EngineFailed("the composed garment does not cover a plausible body region")


class CompositeEngine:
    name = "composite"
    requires_gpu = False

    # Off by default, and the reason is looked at rather than assumed: skin-filling
    # the person's own top under a one-piece removes the fabric but reads as a
    # nude t-shirt, with the t-shirt's own collar line still visible at the neck
    # (docs/composite-limits.md). Kept as a switch so the experiment repeats.
    # The edge bleed is measured and kept off by default, which is not the
    # outcome I wanted: it removes the pale rim a cut-out carries, and it also
    # removes most of the local contrast at the garment's edge on a flat frame,
    # which takes the output under the pipeline's flat-output guard (sharpness
    # 3.45 against a 5.0 floor on the synthetic test frame, 7.41 with it off).
    # The guard was tuned when the rim was still there, so part of what it called
    # sharpness was the rim itself. Sorting that out is a change to the guard, not
    # to the bleed, and not a change to make in a hurry.
    def __init__(self, remove_own_top: bool = False, bleed_edge: bool = False) -> None:
        self.remove_own_top = remove_own_top
        self.bleed_edge = bleed_edge

    def available(self) -> tuple[bool, str]:
        return True, "CPU baseline (no model weights)"

    def run(self, request: TryOnRequest) -> TryOnResult:
        started = time.perf_counter()
        person = request.person.convert("RGB")
        base = to_np(person).astype(np.float32)
        pw, ph = person.size

        mask, gbox = garment_cutout(request.garment)
        inside = mask[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w] > 0
        box_coverage = float(inside.mean()) if inside.size else 0.0
        if box_coverage < MASK_MIN_BOX_COVERAGE:
            raise EngineFailed(
                "the garment could not be separated from its background: the cut-out "
                f"covers {box_coverage:.0%} of the garment box (needs "
                f"{MASK_MIN_BOX_COVERAGE:.0%}). A white garment on a white or pale "
                "background has no colour edge to find. Use a photo on a contrasting "
                "background, or the quality engine (fashn)."
            )
        garment_rgb = to_np(request.garment.convert("RGB"))
        if request.garment_photo_type.value == "flat-lay" and _background_corner(garment_rgb, mask):
            raise EngineFailed("the composed garment would carry a rectangle of source background")
        crop_rgb = garment_rgb[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop_a = mask[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop = np.dstack([crop_rgb, crop_a])
        if self.bleed_edge:
            crop = bleed_edges(crop)
        gh, gw = crop.shape[:2]

        # Placement is landmark-anchored: trousers are two bands with the
        # garment's own crotch row pinned to the body's, so a full-length trouser
        # is not squeezed into a short trapezoid. One band for everything else.
        crotch_fraction = (
            garment_crotch_fraction(crop_a) if request.category.value == "bottoms" else None
        )
        placement = garment_placement(person, request.category.value, crotch_fraction)
        warped = warp_garment(crop, placement, (pw, ph))
        alpha = cv2.GaussianBlur(warped[:, :, 3].astype(np.float32) / 255.0, (0, 0), 1.5)
        fabric = shade_like_person(warped[:, :, :3].astype(np.float32), base, alpha)

        out = base * (1 - alpha[..., None]) + fabric * alpha[..., None]
        out = colour_match(out, base, alpha, strength=0.35)

        faces = detect_faces(person)
        own_top_faded = 0.0
        if self.remove_own_top and request.category.value == "one-pieces" and faces:
            # A composite only pastes over what is there: the person's own top has
            # to go, or a slip dress reads as a top over whatever they wore.
            anchors = placement.anchors
            # anchors.face is the same box as faces[0] whenever a face was found,
            # and this branch only runs when one was; the local keeps mypy honest.
            face_box = faces[0]
            out, own_top_faded = fade_own_top(
                out,
                base,
                face_box,
                band_top=face_box.bottom + 0.05 * face_box.h,
                band_bottom=anchors.waist,
                garment_alpha=alpha,
                silhouette=person_silhouette(person),
            )
        if faces:
            out = paste_face(out, base, faces[0])
        out = finish(out)

        _check_composition(
            out,
            base,
            alpha,
            _upper_face(person, placement.anchors.face),
            placement.top,
            placement.bottom,
        )
        composed = to_pil(out)
        if np.array_equal(to_np(composed), to_np(person)):
            # Nothing landed. Returning this would be a silent no-op sold as a
            # try-on, which is worse than an error.
            raise EngineFailed(
                "the composite produced the input unchanged: the garment did not land on "
                "the person. Refusing to return it as a result."
            )

        meta = {
            "garment_box": [gbox.x, gbox.y, gbox.w, gbox.h],
            "garment_pixels": float((alpha > 0.5).mean()),
            "garment_box_coverage": box_coverage,
            "placement_bands": len(placement.bands),
            "placement_top": round(placement.top, 1),
            "placement_bottom": round(placement.bottom, 1),
            "crotch_fraction": None if crotch_fraction is None else round(crotch_fraction, 3),
            "own_top_faded": round(own_top_faded, 5),
            "faces": len(faces),
            "note": "CPU baseline: geometric warp and blend, not a generative model",
        }
        return TryOnResult(
            images=[composed],
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta=meta,
        )
