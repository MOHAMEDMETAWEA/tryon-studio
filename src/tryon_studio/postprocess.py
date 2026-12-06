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


def skin_reference(person: np.ndarray, face: Box) -> np.ndarray | None:
    """Median skin colour in LAB from the lower half of the face box.

    Skin is picked out with the usual YCrCb window rather than by trusting the
    whole patch, because the box also holds hair, eyes and lips. Returns None
    when too few pixels qualify, and the caller then leaves the person alone
    instead of painting a guessed colour over them.
    """
    # The neck, not the cheek: the chest and shoulders this colour is going onto
    # sit in the same light as the neck, and the face is lit brighter than both.
    h, w = person.shape[:2]
    x0 = int(max(0, face.cx - 0.40 * face.w))
    x1 = int(min(w, face.cx + 0.40 * face.w))
    y0 = int(max(0, face.bottom - 0.10 * face.h))
    y1 = int(min(h, face.bottom + 0.60 * face.h))
    patch = person[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    rgb = patch.astype(np.uint8)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    keep = (
        (ycc[:, 1] >= 133) & (ycc[:, 1] <= 180) & (ycc[:, 2] >= 77) & (ycc[:, 2] <= 135)
    )
    if int(keep.sum()) < 40:
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab[keep], axis=0)


def fade_own_top(
    out: np.ndarray,
    base: np.ndarray,
    face: Box,
    band_top: float,
    band_bottom: float,
    garment_alpha: np.ndarray,
    silhouette: np.ndarray | None = None,
    contrast: float = 0.55,
) -> tuple[np.ndarray, float]:
    """Replace the person's own light top with skin where the garment does not cover.

    A composite can only paste over what is there, so a slip dress over a white
    t-shirt keeps the t-shirt: the straps show white fabric between them and the
    dress reads as a top. This turns those pixels into the person's own skin
    tone, carrying the original luminance across so folds and shading survive,
    and only above the waist, where a one-piece would cover anyway.

    Deliberately narrow: only bright pixels (a light top), only outside the
    garment, only inside the person. A dark top is left alone rather than guessed
    at, and the fraction of pixels it changed is returned so the caller can say
    whether it did anything.
    """
    skin = skin_reference(base, face)
    if skin is None:
        return out, 0.0
    h, w = out.shape[:2]
    y0 = int(np.clip(band_top, 0, h - 2))
    y1 = int(np.clip(band_bottom, y0 + 2, h))
    region = np.zeros((h, w), np.float32)
    region[y0:y1] = 1.0
    if silhouette is not None:
        region *= (silhouette > 0).astype(np.float32)

    lab = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0]
    bright = (lightness > float(skin[0]) + 6).astype(np.float32)
    # Never repaint pixels that are already skin: the neck and the arms are the
    # person's own, and flattening them to one tone is what made the first attempt
    # look like a rash rather than bare skin.
    near_skin = (
        (np.abs(lab[..., 1] - float(skin[1])) < 8) & (np.abs(lab[..., 2] - float(skin[2])) < 8)
    ).astype(np.float32)
    mask = region * bright * (1.0 - near_skin) * (garment_alpha < 0.35).astype(np.float32)
    covered = float(mask.mean())
    if mask.sum() < 200:
        return out, covered

    mean_l = float(lightness[mask > 0.5].mean())
    new_l = np.clip(float(skin[0]) + (lightness - mean_l) * contrast, 0, 255)
    # 25% of the original chroma stays, so the fabric's own tint and shading come
    # through instead of one flat flesh tone.
    new_a = 0.75 * float(skin[1]) + 0.25 * lab[..., 1]
    new_b = 0.75 * float(skin[2]) + 0.25 * lab[..., 2]
    fill_lab = np.dstack([new_l, new_a, new_b])
    fill = cv2.cvtColor(fill_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    feather = cv2.GaussianBlur(mask, (0, 0), 4.0)[..., None]
    return out * (1 - feather) + fill * feather, covered


def bleed_edges(crop: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Push opaque colour outward under the cut-out's own antialiased edge.

    A cut-out keeps the background colour in its semi-transparent rim. Warping
    that rim and blending it leaves a pale outline around the garment, which is
    the clearest "stuck on" tell in a composite. Bleeding the interior colour into
    the rim fixes the colour without shrinking the garment the way eroding does.
    """
    out = crop.astype(np.float32).copy()
    alpha = out[:, :, 3]
    known = alpha > 200
    if not known.any():
        return crop
    kernel = np.ones((3, 3), np.uint8)
    rgb = out[:, :, :3]
    for _ in range(max(1, rounds)):
        # The mean of the known neighbours, not a dilation: a dilation takes the
        # brightest value in the window, which is the pale rim itself, so the rim
        # survives. This copies the interior colour outward instead.
        known_u8 = known.astype(np.float32)
        count = cv2.filter2D(known_u8, cv2.CV_32F, kernel)
        fill = (~known) & (count > 0)
        if not fill.any():
            break
        for channel in range(3):
            total = cv2.filter2D(rgb[..., channel] * known_u8, cv2.CV_32F, kernel)
            rgb[..., channel][fill] = total[fill] / count[fill]
        known = known | fill
    out[:, :, :3] = rgb
    return out


def shade_like_person(
    garment: np.ndarray,
    person: np.ndarray,
    alpha: np.ndarray,
    sigma: float = 45.0,
    limits: tuple[float, float] = (0.88, 1.12),
) -> np.ndarray:
    """Multiply the garment by the person's own broad lighting.

    A flat-lay is lit evenly; the person's photo is not. Without this the garment
    carries its own studio light onto the body and reads as a sticker. The ratio
    is low-frequency and clipped, so it grades the garment toward the photo's
    light without inventing folds it cannot know about.
    """
    mask = alpha > 0.5
    if int(mask.sum()) < 100:
        return garment
    lum = cv2.cvtColor(person.astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    smooth = cv2.GaussianBlur(lum, (0, 0), sigma)
    mean = float(smooth[mask].mean())
    if mean <= 1e-3:
        return garment
    ratio = np.clip(smooth / mean, limits[0], limits[1])
    shaded: np.ndarray = garment * ratio[..., None]
    return np.clip(shaded, 0, 255)
