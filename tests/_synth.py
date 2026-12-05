import cv2
import numpy as np


def person(h=384, w=288):
    img = np.full((h, w, 3), (200, 205, 210), np.uint8)
    cv2.circle(img, (w // 2, 70), 38, (224, 172, 140), -1)
    cv2.rectangle(img, (w // 2 - 70, 110), (w // 2 + 70, 300), (224, 172, 140), -1)
    rng = np.random.default_rng(0)
    n = rng.integers(-6, 6, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)


def garment(rgb, h=300, w=300):
    img = np.full((h, w, 3), 245, np.uint8)
    cv2.rectangle(img, (50, 50), (250, 250), rgb, -1)
    return img


def worn(p, rgb):
    out = p.copy()
    cv2.rectangle(out, (144 - 70, 110), (144 + 70, 300), rgb, -1)
    return out
