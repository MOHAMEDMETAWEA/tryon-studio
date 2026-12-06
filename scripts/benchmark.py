"""Run one engine over a fixed set of person+garment pairs and score the results.

    python scripts/benchmark.py --engine fashn --pairs examples/pairs.json --out bench/fashn

Writes, per pair: the output image, and one row of mechanical metrics. The
metrics do not judge beauty; they catch the failure modes a person notices
immediately: the garment did not land, the colour is off, the face is gone, the
image is soft. Human judgement of drape and fit is recorded separately in
docs/benchmarks.md, from looking at the images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest, TryOnResult
from tryon_studio.engines.base import get_engine
from tryon_studio.imageops import (
    changed_fraction,
    crop_to_aspect,
    load_image,
    sharpness,
    to_np,
)
from tryon_studio.metrics import changed_mask
from tryon_studio.pipeline import verify_result
from tryon_studio.preprocess import detect_faces, garment_cutout, torso_quad


def garment_colour_delta(
    person_result: Image.Image,
    garment: Image.Image,
    category: str = "tops",
    person_input: Image.Image | None = None,
) -> float:
    """LAB colour difference between the garment and where it actually landed.

    The region is the one the render changed, not a fixed torso box. A fixed box
    averages jeans, skin and background into the garment's colour: a navy tee that
    rendered correctly scored 74.8 against a box that was half trousers. With
    ``person_input`` the region is what changed between input and output; without
    it this falls back to the torso box.
    """
    mask, box = garment_cutout(garment)
    crop = garment.crop((box.x, box.y, box.x + box.w, box.y + box.h))
    crop_mask = mask[box.y : box.y + box.h, box.x : box.x + box.w] > 0
    if crop_mask.sum() < 50:
        return float("nan")
    garment_lab = cv2.cvtColor(to_np(crop), cv2.COLOR_RGB2LAB).astype(np.float32)
    garment_mean = garment_lab[crop_mask].mean(axis=0)

    if person_input is not None:
        changed = changed_mask(to_np(person_input), to_np(person_result))
        if changed.sum() >= 200:
            # The mask boundary is a blend of garment and what was underneath:
            # averaging it in drags the colour toward the old pixels. Erode a
            # few pixels so the score is the garment's own colour.
            inner = cv2.erode(changed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            region = inner if inner.sum() >= 200 else changed
            out_lab = cv2.cvtColor(to_np(person_result), cv2.COLOR_RGB2LAB).astype(np.float32)
            return float(np.linalg.norm(out_lab[region].mean(axis=0) - garment_mean))

    quad = torso_quad(person_result, category)
    x0, y0 = int(quad[:, 0].min()), int(quad[:, 1].min())
    x1, y1 = int(quad[:, 0].max()), int(quad[:, 1].max())
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(person_result.width, x1), min(person_result.height, y1)
    region = person_result.crop((x0, y0, x1, y1))
    region_lab = cv2.cvtColor(to_np(region), cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.linalg.norm(region_lab.reshape(-1, 3).mean(axis=0) - garment_mean))


def contact_sheet(
    person: Image.Image, garment: Image.Image, result: Image.Image, height: int = 640
) -> Image.Image:
    def fit(img: Image.Image) -> Image.Image:
        scale = height / img.height
        return img.resize((max(1, round(img.width * scale)), height), Image.Resampling.LANCZOS)

    tiles = [fit(person), fit(garment), fit(result)]
    width = sum(t.width for t in tiles) + 20 * (len(tiles) - 1)
    sheet = Image.new("RGB", (width, height), (245, 245, 245))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + 20
    return sheet


def _run_id(args: argparse.Namespace) -> str:
    """A stable name for this configuration, so a re-run never overwrites images."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    shape = json.dumps(
        {
            "engine": args.engine,
            "steps": list(args.steps),
            "guidance": list(args.guidance_scales),
            "seeds": list(args.seeds),
            "samples": getattr(args, "samples", 1),
            "pairs": args.only or "all",
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(shape.encode()).hexdigest()[:6]
    return f"{stamp}-{digest}"


def _mirror(mirror_dir: str | None, *paths: Path) -> None:
    """Copy finished artefacts somewhere that outlives the session.

    A free Colab session takes its filesystem with it. Losing a rendered image
    loses the only chance to look at it, so each one is copied the moment it
    exists, not at the end of the sweep.
    """
    if not mirror_dir:
        return
    target = Path(mirror_dir)
    target.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            shutil.copy2(path, target / path.name)


def _mirror_rows(mirror_dir: str | None, results_path: Path, rows: list[dict]) -> None:
    """Keep the mirror's results.json current after every row."""
    if not mirror_dir:
        return
    target = Path(mirror_dir)
    target.mkdir(parents=True, exist_ok=True)
    payload = _append_results(results_path, []) if results_path.exists() else rows
    (target / "results.json").write_text(json.dumps(payload, indent=2) + "\n")


def _append_results(path: Path, rows: list[dict]) -> list[dict]:
    """Append to results.json. Earlier experiments are kept, never replaced."""
    existing: list[dict] = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            # A half-written file from an interrupted run is kept beside the new
            # one rather than silently discarded.
            path.rename(path.with_suffix(".corrupt.json"))
    combined = existing + rows
    path.write_text(json.dumps(combined, indent=2))
    return combined


def _cell_name(pair: str, steps: int, guidance: float, seed: int, sample: int) -> str:
    cell = f"{pair}_s{steps}_g{guidance:g}_seed{seed}"
    return cell if sample == 0 else f"{cell}_sample{sample}"


def _finite_round(value: float, digits: int = 4) -> float | None:
    """Round for the results file, turning NaN/inf into null.

    NaN is not valid JSON. A metric that could not be computed has to read as
    missing, not break the whole results file.
    """
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--pairs", default="examples/pairs.json")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--mirror-dir",
        default=None,
        help="copy every image and results.json here as soon as it exists, so a "
        "session that dies mid-sweep still leaves the rows it finished",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=[8],
        help="one or more sampling step counts, e.g. --steps 20 30 40",
    )
    parser.add_argument(
        "--guidance-scales",
        nargs="+",
        type=float,
        default=[1.5],
        help="one or more classifier-free guidance scales, e.g. 1.0 1.5 2.0",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="one or more seeds, e.g. --seeds 42 123",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="single seed (legacy form of --seeds)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="images per cell; every sample is scored and kept",
    )
    parser.add_argument("--only", default=None, help="comma-separated pair names to run")
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = [args.seed]

    if any(step <= 0 for step in args.steps):
        parser.error("--steps values must be positive")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if any(not math.isfinite(scale) or scale < 0 for scale in args.guidance_scales):
        parser.error("--guidance-scales values must be finite and non-negative")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = get_engine(args.engine)
    pairs = json.loads(Path(args.pairs).read_text())
    if not isinstance(pairs, list) or not pairs:
        raise SystemExit(f"pairs manifest must be a non-empty JSON list: {args.pairs}")
    for pair in pairs:
        missing = {"name", "person", "garment", "category"}.difference(pair)
        if missing:
            raise SystemExit(f"pair entry missing {sorted(missing)}: {pair!r}")
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        pairs = [p for p in pairs if p["name"] in wanted]
        if not pairs:
            raise SystemExit(f"no pairs matched --only {args.only}")

    run_id = _run_id(args)
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for pair, steps, guidance, seed in product(pairs, args.steps, args.guidance_scales, args.seeds):
        person = load_image(pair["person"])
        garment = load_image(pair["garment"])
        request = TryOnRequest(
            person=person,
            garment=garment,
            category=Category.parse(pair["category"]),
            garment_photo_type=GarmentPhotoType.parse(pair.get("garment_shot", "model")),
            seed=seed,
            num_samples=args.samples,
            steps=steps,
            guidance_scale=guidance,
            consent=True,
            engine=args.engine,
        )
        started = time.perf_counter()
        result = engine.run(request)
        elapsed = time.perf_counter() - started
        if not result.images:
            # An engine that produced nothing is a row, not a crash: the sweep
            # has to record the failure for the pair it happened on.
            row = {
                "run_id": run_id,
                "pair": pair["name"],
                "category": pair["category"],
                "garment_shot": pair.get("garment_shot", "model"),
                "engine": engine.name,
                "steps": steps,
                "guidance_scale": guidance,
                "seed": seed,
                "sample": None,
                "seconds": round(elapsed, 1),
                "verified": False,
                "status": "fail",
                "unverified": [],
                "failures": ["engine returned no images"],
            }
            rows.append(row)
            print(json.dumps(row))
            continue

        for sample, output in enumerate(result.images):
            native_size = list(output.size)
            cell = _cell_name(pair["name"], steps, guidance, seed, sample)
            output.save(run_dir / f"{cell}.png")
            contact_sheet(person, garment, output).save(run_dir / f"{cell}_sheet.png")
            _mirror(
                getattr(args, "mirror_dir", None),
                run_dir / f"{cell}.png",
                run_dir / f"{cell}_sheet.png",
            )

            # A fixed-size engine reframes the person to its own aspect; compare
            # against the person cropped the same way, never stretched.
            aligned = crop_to_aspect(person, output.size)
            compared = (
                output
                if output.size == aligned.size
                else output.resize(aligned.size, Image.Resampling.LANCZOS)
            )

            # Each sample is verified on its own, so a sweep of samples says
            # which one actually passed instead of only the last one.
            single = TryOnResult(
                images=[output],
                engine=result.engine,
                elapsed_s=result.elapsed_s,
                meta=result.meta,
            )
            check = verify_result(request, single)
            row = {
                "run_id": run_id,
                "pair": pair["name"],
                "category": pair["category"],
                "garment_shot": pair.get("garment_shot", "model"),
                "engine": engine.name,
                "steps": steps,
                "guidance_scale": guidance,
                "seed": seed,
                "sample": sample,
                "seconds": round(elapsed / len(result.images), 1),
                "wall_seconds": round(elapsed, 1),
                "output_size": native_size,
                "changed_fraction": _finite_round(changed_fraction(aligned, compared)),
                "garment_colour_delta": _finite_round(
                    garment_colour_delta(compared, garment, person_input=person), 1
                ),
                "colour_region": "changed-mask" if result.images else "torso-box",
                "torso_coverage": _finite_round(check.metrics.get("torso_coverage", 0.0), 3),
                "torso_mean_delta": _finite_round(check.metrics.get("torso_mean_delta", 0.0), 1),
                "sharpness": _finite_round(sharpness(compared), 1),
                # faces_before is the baseline: a detector that misses the face in
                # both images has not proved the face was preserved.
                "faces_before": len(detect_faces(aligned)),
                "faces_in_output": len(detect_faces(compared)),
                "verified": check.ok,
                "status": check.status,
                "unverified": check.unverified,
                "failures": check.failures,
                "output": str(run_dir / f"{cell}.png"),
                "contact_sheet": str(run_dir / f"{cell}_sheet.png"),
            }
            rows.append(row)
            print(json.dumps(row))
            _mirror_rows(getattr(args, "mirror_dir", None), out_dir / "results.json", rows)

    # Every experiment is appended, so a sweep never destroys an earlier one.
    combined = _append_results(out_dir / "results.json", rows)
    header = (
        "| pair | steps | guidance | seed | sample | seconds | changed | coverage "
        "| mean delta | colour delta | sharpness | faces | status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    body = "".join(
        f"| {r['pair']} | {r['steps']} | {r['guidance_scale']:g} | {r['seed']} "
        f"| {r.get('sample')} "
        f"| {r['seconds']} | {r['changed_fraction']} | {r['torso_coverage']} "
        f"| {r['torso_mean_delta']} | {r['garment_colour_delta']} | {r['sharpness']} "
        f"| {r['faces_in_output']} | {r.get('status') or ('pass' if r['verified'] else 'fail')} |\n"
        for r in rows
    )
    note = (
        "\nSharpness and changed fraction are diagnostics, not a score: a higher\n"
        "number does not mean a more realistic image. The columns that speak to\n"
        "fidelity are colour delta (lower is closer to the garment) and the status\n"
        "column: pass, unverified (a check had nothing to test) or fail. Human\n"
        "judgement of drape and fit lives in\n"
        "docs/benchmarks.md, from looking at the images.\n"
    )
    (run_dir / "results.md").write_text(header + body + note)
    (out_dir / "results.md").write_text(header + body + note)
    print(f"run {run_id}: {len(rows)} renders, {len(combined)} rows in results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
