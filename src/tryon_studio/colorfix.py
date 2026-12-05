"""
colorfix.py - guided colour correction for the worn garment region.

Shifts the garment region of a try-on output toward the colour of the flat-lay
garment photo, in CIELAB, with a feathered mask. Because the shift is a constant
offset per channel, relative shading (folds, shadows) is preserved.

Limits (be honest in the README):
* The flat-lay colour is photographed under studio light; the person photo has
  its own light. Matching the flat-lay exactly can look unnatural. `strength`
  and `l_weight` (how much of the lightness gap to close) exist for that reason;
  tune them on your own test set using the dE00 metric, do not trust defaults.
* This corrects a global colour offset. It does not restore lost texture
  (e.g. wool) or fix per-region colour errors.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage import color as skcolor

from .metrics import _erode, _median_lab, _to_lab, flatlay_mask


def correct_garment_color(
    output_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    mask: np.ndarray,
    strength: float = 0.8,
    l_weight: float = 0.5,
    max_dl: float = 12.0,
    max_dchroma: float = 25.0,
    feather: int = 9,
) -> tuple[np.ndarray, dict]:
    g_lab = _median_lab(garment_rgb, _erode(flatlay_mask(garment_rgb), 6))
    o_lab = _median_lab(output_rgb, _erode(mask, 6))
    if g_lab is None or o_lab is None:
        return output_rgb, {"applied": False, "reason": "region too small"}

    d = g_lab - o_lab
    d_l = float(np.clip(d[0] * l_weight * strength, -max_dl, max_dl))
    d_ab = d[1:] * strength
    n = float(np.hypot(*d_ab))
    if n > max_dchroma:
        d_ab = d_ab * (max_dchroma / n)

    soft = cv2.GaussianBlur(
        _erode(mask, max(feather // 2, 1)).astype(np.float32), (0, 0), feather / 2.0
    )
    alpha = np.clip(soft, 0.0, 1.0)[..., None]

    lab = _to_lab(output_rgb).copy()
    lab[..., 0] = np.clip(lab[..., 0] + alpha[..., 0] * d_l, 0, 100)
    lab[..., 1] += alpha[..., 0] * d_ab[0]
    lab[..., 2] += alpha[..., 0] * d_ab[1]
    out = np.clip(skcolor.lab2rgb(lab) * 255.0, 0, 255).astype(np.uint8)
    return out, {
        "applied": True,
        "delta_L_applied": d_l,
        "delta_ab_applied": [float(x) for x in d_ab],
        "strength": strength,
        "l_weight": l_weight,
    }
