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

from ..contracts import TryOnRequest, TryOnResult
from ..imageops import to_np, to_pil
from ..postprocess import colour_match, finish, paste_face
from ..preprocess import detect_faces, garment_cutout, torso_quad
from .base import EngineFailed

# The cut-out has to cover this much of the detected garment box. A white
# garment on a white or pale background has no colour edge to find, and the
# warp then blends almost nothing: the old code returned the person unchanged
# and recorded it as a result. Measured on the six example garments: the
# separable ones sit at 47-58% of the box, the white shirt on a pale gradient
# at 4%.
MASK_MIN_BOX_COVERAGE = 0.20


class CompositeEngine:
    name = "composite"
    requires_gpu = False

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
        crop_rgb = garment_rgb[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop_a = mask[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop = np.dstack([crop_rgb, crop_a])
        gh, gw = crop.shape[:2]

        quad = torso_quad(person, request.category.value, aspect=gh / gw)
        src = np.array([[0, 0], [gw - 1, 0], [gw - 1, gh - 1], [0, gh - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
        warped = cv2.warpPerspective(
            crop, matrix, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)
        )
        alpha = cv2.GaussianBlur(warped[:, :, 3].astype(np.float32) / 255.0, (0, 0), 1.5)

        out = base * (1 - alpha[..., None]) + warped[:, :, :3].astype(np.float32) * alpha[..., None]
        out = colour_match(out, base, alpha, strength=0.35)

        faces = detect_faces(person)
        if faces:
            out = paste_face(out, base, faces[0])
        out = finish(out)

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
            "faces": len(faces),
            "note": "CPU baseline: geometric warp and blend, not a generative model",
        }
        return TryOnResult(
            images=[composed],
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta=meta,
        )
