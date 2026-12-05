"""Colour matching, face paste-back and finishing."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .imageops import to_np, to_pil
from .preprocess import Box


def colour_match(
    generated: np.ndarray,
    reference: np.ndarray,
    alpha: np.ndarray,
    strength: float = 0.6,
) -> np.ndarray:
    """Pull the garment's colour statistics toward the person's lighting.

    Matches per-channel mean and standard deviation in LAB over the pixels the
    garment covers, then blends by ``strength`` so a bright red shirt does not
    turn into the person's beige wall.
    """
    mask = alpha > 0.5
    if mask.sum() < 50:
        return generated
    gen_lab = cv2.cvtColor(generated.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in range(3):
        g = gen_lab[..., c][mask]
        r = ref_lab[..., c][mask]
        g_mean, g_std = float(g.mean()), float(g.std()) + 1e-6
        r_mean, r_std = float(r.mean()), float(r.std()) + 1e-6
        shifted = (gen_lab[..., c][mask] - g_mean) * (r_std / g_std) + r_mean
        gen_lab[..., c][mask] = g * (1 - strength) + shifted * strength
    out = cv2.cvtColor(np.clip(gen_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return generated * (1 - alpha[..., None]) + out.astype(np.float32) * alpha[..., None]


def paste_face(
    result: np.ndarray, person: np.ndarray, face: Box, feather: float = 0.25
) -> np.ndarray:
    """Copy the original face region back so the person stays recognisable."""
    h, w = result.shape[:2]
    pad_x, pad_y = int(face.w * 0.35), int(face.h * 0.35)
    x0 = max(0, face.x - pad_x)
    y0 = max(0, face.y - pad_y)
    x1 = min(w, face.x + face.w + pad_x)
    y1 = min(h, face.y + face.h + pad_y)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return result
    region: np.ndarray = np.zeros((h, w), np.float32)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cv2.ellipse(
        region,
        (int(cx), int(cy)),
        (int((x1 - x0) / 2), int((y1 - y0) / 2)),
        0,
        0,
        360,
        1.0,
        -1,
    )
    region = cv2.GaussianBlur(region, (0, 0), max(1.0, feather * min(x1 - x0, y1 - y0)))
    a = region[..., None]
    return result * (1 - a) + person * a


def finish(img: np.ndarray, sharpen: float = 0.25) -> np.ndarray:
    """Light unsharp mask; keeps the output from looking soft next to the photo."""
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img + sharpen * (img - blur), 0, 255)


def as_image(arr: np.ndarray) -> Image.Image:
    return to_pil(np.clip(arr, 0, 255))


def rgb_array(img: Image.Image) -> np.ndarray:
    return to_np(img).astype(np.float32)
