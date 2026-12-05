"""Image loading, resizing and simple measurable image properties."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path: str | Path, max_side: int | None = 1600) -> Image.Image:
    """Load an image as RGB, honouring EXIF orientation."""
    img: Image.Image = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img = fit_longest_side(img, max_side)
    return img


def to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


def fit_longest_side(img: Image.Image, target: int) -> Image.Image:
    w, h = img.size
    scale = target / max(w, h)
    if scale >= 1:
        return img
    return img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(arr).astype(np.uint8), mode="RGB")


def save_image(img: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian. Higher is sharper."""
    gray = cv2.cvtColor(to_np(img), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def letterbox(img: Image.Image, size: tuple[int, int], fill: int = 255) -> Image.Image:
    """Fit ``img`` inside ``size`` (w, h) without cropping, padding with ``fill``."""
    target_w, target_h = size
    scale = min(target_w / img.width, target_h / img.height)
    new_w, new_h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (fill, fill, fill))
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def changed_fraction(before: Image.Image, after: Image.Image, threshold: int = 8) -> float:
    """Share of pixels that differ by more than ``threshold`` in any channel."""
    if before.size != after.size:
        raise ValueError("images must be the same size")
    a = to_np(before).astype(np.int16)
    b = to_np(after).astype(np.int16)
    diff = np.abs(a - b).max(axis=2)
    return float((diff > threshold).mean())


def change_stats(
    before: Image.Image, after: Image.Image, pixel_threshold: int = 10
) -> tuple[float, float]:
    """How much of the frame changed, and how strongly.

    Returns ``(share, mean_delta)``: the share of pixels whose summed RGB change
    is above ``pixel_threshold``, and the mean summed absolute difference over
    the whole frame (0-765). Share alone cannot tell a real garment swap from a
    small pasted patch; the mean says whether the change is substantial.
    """
    if before.size != after.size:
        raise ValueError("images must be the same size")
    a = to_np(before).astype(np.int16)
    b = to_np(after).astype(np.int16)
    diff = np.abs(a - b).sum(axis=2)
    return float((diff > pixel_threshold).mean()), float(diff.mean())


def crop_to_aspect(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Centre-crop ``img`` to the aspect ratio of ``size`` without distorting it.

    An engine with a fixed output aspect (2:3, say) reframes the person instead
    of stretching them. Metrics have to compare like with like, so the person is
    cropped to the engine's frame before anything is measured.
    """
    target = size[0] / size[1]
    width, height = img.size
    if abs(width / height - target) < 1e-6:
        return img
    if width / height > target:
        new_w = max(1, round(height * target))
        left = (width - new_w) // 2
        return img.crop((left, 0, left + new_w, height))
    new_h = max(1, round(width / target))
    top = (height - new_h) // 2
    return img.crop((0, top, width, top + new_h))
