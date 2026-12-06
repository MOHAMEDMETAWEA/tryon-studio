"""Re-score images that already exist. Nothing is rendered again.

    python scripts/remeasure.py --run bench/fashn/20261206-010855-f5f828 --pairs examples/pairs.json

The point is to change the measurement without changing the picture: when a
metric is wrong, the honest fix is to recompute it on the same pixels and show
both numbers, not to render a fresh sweep and present new images as if the old
ones had been fine.

Reads the run's results.json for the old numbers and for each row's output path,
finds the person and garment image the row was made from in the pairs manifest,
and rewrites: colour delta (changed-mask region), face status (pass, unverified
or fail), and the mechanical checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import garment_colour_delta
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest, TryOnResult
from tryon_studio.imageops import load_image
from tryon_studio.pipeline import verify_result


def _rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    rows = data.get("results") or data.get("rows")
    if not isinstance(rows, list):
        raise SystemExit(f"cannot find a row list in {path}")
    return rows


def _output_for(run_dir: Path, row: dict) -> Path | None:
    """The image this row scored: its recorded path, else the run dir by name."""
    recorded = row.get("output")
    if recorded:
        path = Path(recorded)
        if path.exists():
            return path
    candidates = []
    if row.get("pair"):
        stem = f"{row['pair']}_s{row.get('steps')}_g{row.get('guidance_scale')}"
        candidates.append(run_dir / f"{stem}_seed{row.get('seed')}.png")
        candidates.append(run_dir / f"{row['pair']}.png")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _pair_for(pairs: list[dict], name: str) -> dict | None:
    for pair in pairs:
        if pair["name"] == name:
            return pair
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run directory holding results.json")
    parser.add_argument("--pairs", default="examples/pairs.json")
    parser.add_argument("--out", default=None, help="default: <run>/remeasured.json")
    args = parser.parse_args()

    run_dir = Path(args.run)
    results_path = run_dir / "results.json"
    if not results_path.exists():
        raise SystemExit(f"no results.json in {run_dir}")
    pairs = json.loads(Path(args.pairs).read_text())
    out_path = Path(args.out) if args.out else run_dir / "remeasured.json"

    rows = _rows(results_path)
    remeasured: list[dict] = []
    for row in rows:
        name = row.get("pair") or ""
        output_path = _output_for(run_dir, row)
        pair = _pair_for(pairs, name)
        if output_path is None or pair is None:
            remeasured.append({**row, "remeasure": "skipped: no image or no pair entry"})
            continue

        person = load_image(pair["person"])
        garment = load_image(pair["garment"])
        category = Category.parse(pair["category"])
        request = TryOnRequest(
            person=person,
            garment=garment,
            category=category,
            garment_photo_type=GarmentPhotoType.parse(pair.get("garment_shot", "model")),
            seed=int(row.get("seed") or 42),
            steps=int(row.get("steps") or 0),
            guidance_scale=float(row.get("guidance_scale") or 1.0),
            consent=True,
            engine=row.get("engine"),
        )
        output = Image.open(output_path).convert("RGB")
        result = TryOnResult(images=[output], engine=row.get("engine") or "unknown", elapsed_s=0.0)
        check = verify_result(request, result)
        colour = garment_colour_delta(output, garment, category=category.value, person_input=person)

        remeasured.append(
            {
                "pair": name,
                "steps": row.get("steps"),
                "guidance_scale": row.get("guidance_scale"),
                "seed": row.get("seed"),
                "seconds": row.get("seconds"),
                "colour_delta_before": row.get("garment_colour_delta"),
                "colour_delta_changed_mask": None if colour != colour else round(colour, 1),
                "faces_before": int(check.metrics.get("faces_before", 0)),
                "faces_in_output": int(check.metrics.get("faces_after", 0)),
                "face_detector_available": check.metrics.get("face_detector_available") == 1.0,
                "status": check.status,
                "unverified": check.unverified,
                "failures": check.failures,
                "torso_coverage": round(check.metrics.get("torso_coverage", 0.0), 3),
                "output": str(output_path),
            }
        )

    out_path.write_text(json.dumps(remeasured, indent=2) + "\n")
    header = (
        "| pair | steps | guidance | colour delta (torso box) | colour delta (changed mask) "
        "| faces in/out | status |\n| --- | --- | --- | --- | --- | --- | --- |\n"
    )
    body = "".join(
        f"| {r.get('pair')} | {r.get('steps')} | {r.get('guidance_scale')} "
        f"| {r.get('colour_delta_before')} | {r.get('colour_delta_changed_mask')} "
        f"| {r.get('faces_before')}/{r.get('faces_in_output')} | {r.get('status')} |\n"
        for r in remeasured
    )
    print(header + body)
    print(f"re-scored {len(remeasured)} rows, wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
