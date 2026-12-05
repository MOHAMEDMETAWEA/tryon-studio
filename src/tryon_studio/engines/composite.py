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
        garment_rgb = to_np(request.garment.convert("RGB"))
        crop_rgb = garment_rgb[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop_a = mask[gbox.y : gbox.y + gbox.h, gbox.x : gbox.x + gbox.w]
        crop = np.dstack([crop_rgb, crop_a])
        gh, gw = crop.shape[:2]

        quad = torso_quad(person, request.category.value)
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

        meta = {
            "garment_box": [gbox.x, gbox.y, gbox.w, gbox.h],
            "garment_pixels": float((alpha > 0.5).mean()),
            "faces": len(faces),
            "note": "CPU baseline: geometric warp and blend, not a generative model",
        }
        return TryOnResult(
            images=[to_pil(out)],
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta=meta,
        )
