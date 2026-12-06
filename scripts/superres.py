"""Super-resolution on CPU, with a test that can tell detail from invention.

The renders are 576x768. A product page wants 1500+ on the short side. The
question this script answers is not "does it produce a bigger file" but "does it
recover fabric detail that is really there, or does it draw plausible texture
that is not".

Two experiments:

  --mode reference   Take a high-resolution image, throw away three quarters of
                     its pixels, upscale it back with bicubic and with the model,
                     and compare both against the original. PSNR and SSIM say
                     which is closer to the truth; the Laplacian variance says
                     which recovers the high-frequency energy the downscale
                     destroyed without overshooting it.

  --mode render      Take a committed 576x768 render up to product-page size both
                     ways and write the crops to look at.

Weights: Real-ESRGAN's `realesr-general-x4v3` (BSD-3, 4.9 MB). The network is
SRVGGNetCompact; its shape is read from the checkpoint rather than hard-coded, so
a different checkpoint of the same family loads too.

    python scripts/superres.py --mode reference --image examples/person_generated.png \
        --weights sr-weights/realesr-general-x4v3.pth --out /tmp/sr
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TILE = 128
OVERLAP = 16


class ResidualDenseBlock(torch.nn.Module):
    def __init__(self, num_feat: int = 64, num_grow: int = 32) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(num_feat, num_grow, 3, 1, 1)
        self.conv2 = torch.nn.Conv2d(num_feat + num_grow, num_grow, 3, 1, 1)
        self.conv3 = torch.nn.Conv2d(num_feat + 2 * num_grow, num_grow, 3, 1, 1)
        self.conv4 = torch.nn.Conv2d(num_feat + 3 * num_grow, num_grow, 3, 1, 1)
        self.conv5 = torch.nn.Conv2d(num_feat + 4 * num_grow, num_feat, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(torch.nn.Module):
    def __init__(self, num_feat: int = 64, num_grow: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(torch.nn.Module):
    """RealESRGAN's x4plus network: 23 RRDB blocks, 16.7 M parameters."""

    def __init__(self, num_feat: int = 64, num_block: int = 23, num_grow: int = 32) -> None:
        super().__init__()
        self.conv_first = torch.nn.Conv2d(3, num_feat, 3, 1, 1)
        self.body = torch.nn.Sequential(*[RRDB(num_feat, num_grow) for _ in range(num_block)])
        self.conv_body = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = torch.nn.Conv2d(num_feat, 3, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(
            self.conv_up1(torch.nn.functional.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        feat = self.lrelu(
            self.conv_up2(torch.nn.functional.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def _idx(key: str) -> int:
    return int(key.split(".")[0])


def build(weights: Path) -> tuple[torch.nn.Module, int, bool]:
    """Load a checkpoint and build the network its keys describe.

    Returns the net, the upscale factor, and whether the net predicts a residual
    (SRVGGNetCompact does; RRDBNet predicts the image directly).
    """
    state = torch.load(weights, map_location="cpu")
    for key in ("params_ema", "params"):
        if key in state:
            state = state[key]
            break
    if any(k.startswith("conv_first.") for k in state):
        blocks = len({k.split(".")[1] for k in state if k.startswith("body.")})
        net = RRDBNet(num_feat=int(state["conv_first.weight"].shape[0]), num_block=blocks)
        net.load_state_dict(state, strict=True)
        net.eval()
        return net, 4, False

    # checkpoints in this family carry the module prefix ("body.0.weight") and
    # some do not ("0.weight"); a plain Sequential matches the latter, so strip it
    state = {k.removeprefix("body."): v for k, v in state.items()}
    convs = sorted((k for k in state if k.endswith(".weight") and state[k].dim() == 4), key=_idx)
    feat = int(state[convs[0]].shape[0])
    inner = [k for k in convs if k not in (convs[0], convs[-1])]
    out_ch = int(state[convs[-1]].shape[0])
    upscale = int(round((out_ch / 3) ** 0.5))

    body: list[torch.nn.Module] = [
        torch.nn.Conv2d(3, feat, 3, 1, 1),
        torch.nn.PReLU(num_parameters=feat),
    ]
    for _ in inner:
        body += [torch.nn.Conv2d(feat, feat, 3, 1, 1), torch.nn.PReLU(num_parameters=feat)]
    body.append(torch.nn.Conv2d(feat, out_ch, 3, 1, 1))

    net = torch.nn.Sequential(*body, torch.nn.PixelShuffle(upscale))
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not fit the network: {missing} {unexpected}")
    net.eval()
    return net, upscale, True


def upscale_image(
    net: torch.nn.Module, image: Image.Image, upscale: int, residual: bool = True
) -> Image.Image:
    """Tiled inference: the whole frame at once needs more memory than this box has."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    out = np.zeros((h * upscale, w * upscale, 3), dtype=np.float32)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
            y1, x1 = min(h, y + TILE + OVERLAP), min(w, x + TILE + OVERLAP)
            patch = torch.from_numpy(rgb[y0:y1, x0:x1]).permute(2, 0, 1)[None]
            with torch.no_grad():
                # the network predicts the residual: the nearest-neighbour upscale is
                # added back, exactly as the reference implementation does
                pred = net(patch)
                if residual:
                    base = torch.nn.functional.interpolate(
                        patch, scale_factor=upscale, mode="nearest"
                    )
                    pred = pred + base
                big = pred.clamp(0, 1)[0].permute(1, 2, 0).numpy()
            # keep only the tile's own area, not the overlap we added for context
            top = (y - y0) * upscale
            left = (x - x0) * upscale
            ty = min(TILE, h - y) * upscale
            tx = min(TILE, w - x) * upscale
            out[y * upscale : y * upscale + ty, x * upscale : x * upscale + tx] = big[
                top : top + ty, left : left + tx
            ]
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    ga = (a @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
    gb = (b @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
    return float(structural_similarity(ga, gb, data_range=1.0))


def sharpness(img: np.ndarray) -> float:
    import cv2

    gray = (img @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def reference(net, image: Image.Image, upscale: int, out: Path, tag: str, residual=True) -> None:
    hr = image.convert("RGB")
    lr = hr.resize((hr.width // 2, hr.height // 2), Image.Resampling.LANCZOS)
    bicubic = lr.resize(hr.size, Image.Resampling.BICUBIC)
    t0 = time.time()
    sr_big = upscale_image(net, lr, upscale, residual)
    seconds = time.time() - t0
    sr = sr_big.resize(hr.size, Image.Resampling.LANCZOS)

    truth = np.asarray(hr, dtype=np.float32) / 255.0
    for name, img in (("bicubic", bicubic), ("superres", sr)):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        print(
            f"{tag}\t{name}\tpsnr={psnr(truth, arr):.2f}\t"
            f"ssim={ssim_gray(truth, arr):.4f}\tsharp={sharpness(arr):.6f}"
        )
    print(f"{tag}\ttruth\tpsnr=--\tssim=--\tsharp={sharpness(truth):.6f}")
    print(f"{tag}\tseconds={seconds:.1f} lr={lr.size} out={sr_big.size}")

    out.mkdir(parents=True, exist_ok=True)
    bicubic.save(out / f"{tag}-bicubic.png")
    sr.save(out / f"{tag}-superres.png")
    hr.save(out / f"{tag}-truth.png")

    # a fabric crop, at the same place, at 2x for looking at
    cw, ch = hr.width // 3, hr.height // 4
    cx, cy = hr.width // 3, hr.height // 2
    for name, img in (("bicubic", bicubic), ("superres", sr), ("truth", hr)):
        crop = img.crop((cx, cy, cx + cw, cy + ch))
        crop.resize((cw * 2, ch * 2), Image.Resampling.NEAREST).save(out / f"{tag}-crop-{name}.png")


def render(
    net, image: Image.Image, upscale: int, out: Path, tag: str, target: int, residual=True
) -> None:
    t0 = time.time()
    big = upscale_image(net, image, upscale, residual)
    seconds = time.time() - t0
    scale = target / min(big.size)
    sr = big.resize((round(big.width * scale), round(big.height * scale)), Image.Resampling.LANCZOS)
    bicubic = image.resize(sr.size, Image.Resampling.BICUBIC)
    out.mkdir(parents=True, exist_ok=True)
    sr.save(out / f"{tag}-superres-{sr.width}x{sr.height}.png")
    bicubic.save(out / f"{tag}-bicubic-{sr.width}x{sr.height}.png")
    print(f"{tag}\t{image.size} -> {big.size} in {seconds:.1f}s -> {sr.size}")

    # the same fabric patch from both, magnified so the difference is visible
    w, h = image.size
    box = (int(w * 0.30), int(h * 0.34), int(w * 0.62), int(h * 0.50))
    for name, img in (("bicubic", bicubic), ("superres", sr)):
        crop = img.crop(
            (
                int(box[0] * sr.width / w),
                int(box[1] * sr.height / h),
                int(box[2] * sr.width / w),
                int(box[3] * sr.height / h),
            )
        )
        crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.NEAREST).save(
            out / f"{tag}-crop-{name}.png"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("reference", "render"), default="reference")
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="superres-out")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--target", type=int, default=1500)
    args = ap.parse_args()

    net, upscale, residual = build(Path(args.weights))
    image = Image.open(args.image).convert("RGB")
    tag = args.tag or Path(args.image).stem
    out = Path(args.out)
    if args.mode == "reference":
        reference(net, image, upscale, out, tag, residual)
    else:
        render(net, image, upscale, out, tag, args.target, residual)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
