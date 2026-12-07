"""Render one pair at a chosen resolution and report time and peak GPU memory.

The engine keeps the person image's resolution (docs/benchmarks.md: "output size
input size"), so the way to ask for 768x1024 is to hand it a 768x1024 person image.
This script does exactly that and nothing else: it prints wall-clock seconds and
the peak CUDA allocation, and writes the output beside the other renders.

    python scripts/render_size.py --pair dress --width 768 --height 1024 \
        --steps 30 --guidance 1.5 --seed 42 --out /content/tryon-colab/big
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest  # noqa: E402
from tryon_studio.engines import get_engine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--pairs", default="examples/pairs.json")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--engine", default="fashn")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = {p["name"]: p for p in json.loads(Path(args.pairs).read_text())}
    if args.pair not in pairs:
        raise SystemExit(f"no pair named {args.pair!r} in {args.pairs}")
    pair = pairs[args.pair]

    person = Image.open(pair["person"]).convert("RGB")
    person = person.resize((args.width, args.height), Image.Resampling.LANCZOS)
    garment = Image.open(pair["garment"]).convert("RGB")

    engine = get_engine(args.engine)
    ok, reason = engine.available()
    if not ok:
        raise SystemExit(f"engine {args.engine} not usable: {reason}")

    import torch  # imported here so the CPU path does not need it at module load

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    request = TryOnRequest(
        person=person,
        garment=garment,
        category=Category(pair["category"]),
        garment_photo_type=GarmentPhotoType(pair.get("garment_photo_type", "flat-lay")),
        seed=args.seed,
        steps=args.steps,
        guidance_scale=args.guidance,
    )
    started = time.perf_counter()
    result = engine.run(request)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{args.pair}_{args.width}x{args.height}_s{args.steps}_g{args.guidance:g}.png"
    image = result.images[0]
    image.save(dst)

    smi = shutil.which("nvidia-smi")
    gpu = "nvidia-smi not found"
    if smi:
        try:
            gpu = subprocess.run(  # noqa: S603 - a fixed argument list, resolved path
                [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except OSError:
            gpu = "nvidia-smi failed"

    # One line, one JSON object: the numbers a report is allowed to quote.
    measured = {
        "pair": args.pair,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "guidance": args.guidance,
        "gpu": gpu,
        "seconds": round(elapsed, 1),
        "peak_mib": round(peak, 0),
        "peak_method": "torch.cuda.max_memory_allocated after reset_peak_memory_stats",
        "output_size": list(image.size),
        "output": str(dst),
    }
    print(
        f"SIZE OK {args.pair} {args.width}x{args.height} steps={args.steps} "
        f"guidance={args.guidance:g} seconds={elapsed:.1f} peak_mib={peak:.0f} -> {dst}"
    )
    print("MEASURED " + json.dumps(measured))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
