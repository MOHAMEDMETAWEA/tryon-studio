"""Command line entry point.

tryon-studio --person me.jpg --garment shirt.jpg --category tops --consent --out out/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import EngineFailed, available_engines
from .imageops import load_image, save_image
from .safety import SafetyError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tryon-studio", description=__doc__)
    p.add_argument("--person", help="photo of the person")
    p.add_argument("--garment", help="photo of the garment")
    p.add_argument("--category", default="tops", help="tops | bottoms | one-pieces")
    p.add_argument("--garment-type", default="model", choices=[t.value for t in GarmentPhotoType])
    p.add_argument("--engine", default=None, help="composite | fashn (default: best available)")
    p.add_argument("--out", default="outputs", help="directory for the result images")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--consent", action="store_true", help="the person in the photo agreed")
    p.add_argument("--list-engines", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_engines:
        print(json.dumps(available_engines(), indent=2))
        return 0
    if not args.person or not args.garment:
        print("--person and --garment are required", file=sys.stderr)
        return 2

    request = TryOnRequest(
        person=load_image(args.person),
        garment=load_image(args.garment),
        category=Category.parse(args.category),
        garment_photo_type=GarmentPhotoType(args.garment_type),
        seed=args.seed,
        num_samples=args.samples,
        steps=args.steps,
        consent=args.consent,
        engine=args.engine,
    )
    try:
        report = TryOnAgent(engine_name=args.engine).run(request)
    except (SafetyError, EngineFailed) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 3

    out_dir = Path(args.out)
    written = []
    for i, image in enumerate(report.images):
        written.append(str(save_image(image, out_dir / f"tryon_{i}.png")))
    payload = report.to_dict()
    payload["written"] = written
    print(json.dumps(payload, indent=2))
    return 0 if report.images else 1


if __name__ == "__main__":
    raise SystemExit(main())
