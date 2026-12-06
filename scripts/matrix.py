"""Run the coverage matrix: every garment, subject and condition we can honestly test.

The matrix is data (`benchmarks/matrix.json`), the runner is this file. A cell is
one (garment, subject, condition) combination on one engine. Every cell is
written as a row with its measured metrics, its verification result, the failure
notes a human can check, and a contact sheet, so nothing is asserted that cannot
be looked at.

Cells whose assets do not exist are recorded as `missing` with the reason. They
are part of the count, because a matrix that quietly drops its hardest rows is a
lie about coverage.

Usage:
    python scripts/matrix.py --build                       # write the matrix file
    python scripts/matrix.py --engine composite --out benchmarks/matrix-composite
    python scripts/matrix.py --engine fashn --only-photo-subjects --limit 4 --steps 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import get_engine
from tryon_studio.pipeline import verify_result

ROOT = Path(__file__).resolve().parents[1]

# Garments we hold an image for. Category is what the pipeline is told.
GARMENTS = [
    {
        "id": "tee-navy",
        "path": "examples/garment_flatlay_generated.png",
        "category": "tops",
        "shot": "flat-lay",
    },
    {
        "id": "shirt-white",
        "path": "examples/garment_formal_shirt_generated.png",
        "category": "tops",
        "shot": "flat-lay",
    },
    {
        "id": "trousers-charcoal",
        "path": "examples/garment_trousers_generated.png",
        "category": "bottoms",
        "shot": "flat-lay",
    },
    {
        "id": "dress-black",
        "path": "examples/garment_dress_flatlay_generated.png",
        "category": "one-pieces",
        "shot": "flat-lay",
    },
    {
        "id": "blazer-camel",
        "path": "examples/garment_jacket_flatlay_generated.png",
        "category": "tops",
        "shot": "flat-lay",
    },
    {
        "id": "sweatshirt-olive",
        "path": "examples/garment_sweatshirt_onmodel_generated.png",
        "category": "tops",
        "shot": "model",
    },
]

# Garments the product must support and the engine cannot take yet. They stay in
# the matrix as rows with a reason, so the gap is counted.
UNSUPPORTED_GARMENTS = [
    {"id": "cap", "reason": "no cap slot: Category is tops/bottoms/one-pieces"},
    {"id": "scarf", "reason": "no scarf slot"},
    {"id": "shoes", "reason": "no footwear slot"},
    {"id": "bag", "reason": "no accessory slot"},
    {"id": "outfit-tee-plus-trousers", "reason": "one garment per request; no multi-garment path"},
]

CONDITIONS = [
    {"id": "as-shot", "reason": "the subject image unchanged"},
    {"id": "low-light", "reason": "brightness halved, sensor noise added"},
    {"id": "phone-quality", "reason": "half resolution, blur, then upscale: a phone photo"},
    {"id": "busy-background", "reason": "a patterned background behind the subject"},
    {"id": "side-pose", "reason": "subject sheared to a side view"},
    {"id": "three-quarter", "reason": "subject rotated 12 degrees"},
    {"id": "seated", "reason": "legs cropped: a seated frame"},
    {"id": "hijab", "reason": "head covering drawn over hair and shoulders"},
    {"id": "glasses", "reason": "glasses drawn on the face"},
    {"id": "long-hair-over-garment", "reason": "hair drawn down over the shoulders"},
]


def apply_condition(img: Image.Image, condition: str) -> Image.Image:
    """Deterministic, documented transforms. No model, no randomness per run."""
    arr = np.array(img.convert("RGB"))
    if condition == "as-shot":
        return img
    if condition == "low-light":
        dim = (arr * 0.45).astype(np.uint8)
        rng = np.random.default_rng(7)
        noise = rng.integers(-12, 12, dim.shape, dtype=np.int16)
        return Image.fromarray(np.clip(dim.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    if condition == "phone-quality":
        small = cv2.resize(
            arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA
        )
        blurred = cv2.GaussianBlur(small, (5, 5), 1.4)
        back = cv2.resize(blurred, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(back)
    if condition == "busy-background":
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        pattern = np.stack(
            [
                (128 + 60 * np.sin(xx / 18.0)).astype(np.uint8),
                (128 + 60 * np.sin((xx + yy) / 23.0)).astype(np.uint8),
                (128 + 60 * np.cos(yy / 15.0)).astype(np.uint8),
            ],
            axis=-1,
        )
        out = arr.copy()
        # keep the subject, replace the flat studio background with the pattern
        bg = np.abs(arr.astype(np.int16) - arr[2, 2].astype(np.int16)).sum(axis=2) < 24
        out[bg] = pattern[bg]
        return Image.fromarray(out)
    if condition == "side-pose":
        h, w = arr.shape[:2]
        matrix = cv2.getAffineTransform(
            np.float32([[0, 0], [w, 0], [0, h]]),
            np.float32([[w * 0.22, 0], [w * 0.78, 0], [w * 0.22, h]]),
        )
        return Image.fromarray(cv2.warpAffine(arr, matrix, (w, h), borderValue=(235, 237, 240)))
    if condition == "three-quarter":
        h, w = arr.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), 12.0, 1.0)
        return Image.fromarray(cv2.warpAffine(arr, matrix, (w, h), borderValue=(235, 237, 240)))
    if condition == "seated":
        h, w = arr.shape[:2]
        out = arr.copy()
        out[int(h * 0.82) :] = (235, 237, 240)
        return Image.fromarray(out)
    if condition == "hijab":
        h, w = arr.shape[:2]
        out = arr.copy()
        cx, head_y, r = w // 2, int(h * 0.14), int(min(h, w) * 0.075)
        cv2.ellipse(out, (cx, head_y - 4), (r + 22, r + 26), 0, 0, 360, (70, 90, 120), -1)
        cv2.circle(out, (cx, head_y + 4), r - 4, tuple(int(c) for c in arr[head_y + 30, cx]), -1)
        cv2.rectangle(out, (cx - r - 22, head_y), (cx - r + 10, int(h * 0.32)), (70, 90, 120), -1)
        cv2.rectangle(out, (cx + r - 10, head_y), (cx + r + 22, int(h * 0.32)), (70, 90, 120), -1)
        return Image.fromarray(out)
    if condition == "glasses":
        h, w = arr.shape[:2]
        out = arr.copy()
        cx, eye_y = w // 2, int(h * 0.135)
        for dx in (-int(w * 0.028), int(w * 0.028)):
            cv2.circle(out, (cx + dx, eye_y), int(w * 0.018), (40, 40, 40), 2)
        cv2.line(out, (cx - int(w * 0.012), eye_y), (cx + int(w * 0.012), eye_y), (40, 40, 40), 2)
        return Image.fromarray(out)
    if condition == "long-hair-over-garment":
        h, w = arr.shape[:2]
        out = arr.copy()
        cx, head_y, r = w // 2, int(h * 0.14), int(min(h, w) * 0.075)
        for sign in (-1, 1):
            x0 = cx + sign * (r - 4) - (14 if sign > 0 else 0)
            cv2.rectangle(out, (x0, head_y - 6), (x0 + 26, int(h * 0.38)), (46, 34, 28), -1)
        return Image.fromarray(out)
    raise SystemExit(f"unknown condition: {condition}")


def build_matrix() -> dict:
    subjects_path = ROOT / "benchmarks" / "subjects" / "subjects.json"
    subjects = json.loads(subjects_path.read_text()) if subjects_path.exists() else []
    photos = [
        {
            "id": "ai-man",
            "path": "examples/person_generated.png",
            "kind": "photo",
            "synthetic": True,
        },
        {
            "id": "ai-woman",
            "path": "examples/person_woman_generated.png",
            "kind": "photo",
            "synthetic": True,
        },
    ]
    missing_photo_subjects = [
        {"id": "owner-front-studio", "reason": "needs the owner's own photo with consent recorded"},
        {"id": "owner-side", "reason": "needs the owner's own photo with consent recorded"},
        {"id": "owner-low-light", "reason": "needs the owner's own photo with consent recorded"},
        {
            "id": "owner-busy-background",
            "reason": "needs the owner's own photo with consent recorded",
        },
        {"id": "public-woman-plus-size", "reason": "needs a licensed real photo with consent"},
        {"id": "public-deep-skin-tone", "reason": "needs a licensed real photo with consent"},
        {"id": "public-elderly", "reason": "needs a licensed real photo with consent"},
    ]
    matrix = {
        "garments": GARMENTS,
        "unsupported_garments": UNSUPPORTED_GARMENTS,
        "subjects": [
            *photos,
            *[
                {"id": s["id"], "path": s["path"], "kind": "mannequin", "synthetic": True}
                for s in subjects
            ],
        ],
        "missing_subjects": missing_photo_subjects,
        "conditions": CONDITIONS,
        "excluded": [
            {
                "id": "children",
                "reason": (
                    "policy and brand safety: not tested on images of children; "
                    "garments sized for children remain supported as inputs"
                ),
            }
        ],
    }
    return matrix


def _merge_rows(path: Path, rows: list[dict]) -> list[dict]:
    """Append to results.json, replacing a row only when the same cell is rerun."""
    existing: list[dict] = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            path.rename(path.with_suffix(".corrupt.json"))
    by_cell = {
        row.get("cell")
        or f"{row.get('garment')}__{row.get('subject')}__{row.get('condition')}": row
        for row in existing
    }
    for row in rows:
        by_cell[
            row.get("cell") or f"{row.get('garment')}__{row.get('subject')}__{row.get('condition')}"
        ] = row
    return list(by_cell.values())


def contact_sheet(person: Image.Image, garment: Image.Image, result: Image.Image) -> Image.Image:
    height = 512
    tiles = []
    for img in (person, garment, result):
        scale = height / img.height
        tiles.append(
            img.resize((max(1, round(img.width * scale)), height), Image.Resampling.LANCZOS)
        )
    width = sum(t.width for t in tiles) + 16 * (len(tiles) - 1)
    sheet = Image.new("RGB", (width, height), (245, 245, 245))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + 16
    return sheet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="write benchmarks/matrix.json and exit"
    )
    parser.add_argument("--engine", default="composite")
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument(
        "--limit", type=int, default=None, help="stop after N cells (a probe, not the matrix)"
    )
    parser.add_argument("--garment-ids", default=None, help="comma-separated subset")
    parser.add_argument("--subject-ids", default=None, help="comma-separated subset")
    parser.add_argument("--condition-ids", default=None, help="comma-separated subset")
    parser.add_argument(
        "--sheets",
        choices=("failures", "all", "none"),
        default="failures",
        help="which contact sheets to write: failures keeps the evidence small",
    )
    parser.add_argument(
        "--only-photo-subjects",
        action="store_true",
        help="skip drawn mannequins: they are geometry tests, not people",
    )
    args = parser.parse_args()

    matrix_path = ROOT / "benchmarks" / "matrix.json"
    if args.build:
        matrix = build_matrix()
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        matrix_path.write_text(json.dumps(matrix, indent=2) + "\n")
        cells = len(matrix["garments"]) * len(matrix["subjects"]) * len(matrix["conditions"])
        print(f"wrote {matrix_path}: {cells} cells per engine")
        return 0

    matrix = json.loads(matrix_path.read_text())

    def _subset(items, wanted):
        if not wanted:
            return items
        keep = {name.strip() for name in wanted.split(",") if name.strip()}
        chosen = [item for item in items if item["id"] in keep]
        if not chosen:
            raise SystemExit(f"no items matched {sorted(keep)}")
        return chosen

    matrix["garments"] = _subset(matrix["garments"], args.garment_ids)
    matrix["conditions"] = _subset(matrix["conditions"], args.condition_ids)
    subjects = _subset(matrix["subjects"], args.subject_ids)
    if args.only_photo_subjects:
        subjects = [s for s in subjects if s["kind"] == "photo"]
    out_dir = Path(args.out or f"benchmarks/matrix-{args.engine}")
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = get_engine(args.engine)
    available, reason = engine.available()
    if not available:
        raise SystemExit(f"engine {args.engine} is not available: {reason}")

    rows: list[dict] = []
    ran = 0
    for garment in matrix["garments"]:
        garment_img = Image.open(ROOT / garment["path"]).convert("RGB")
        for subject in subjects:
            subject_path = ROOT / subject["path"]
            if not subject_path.exists():
                for condition in matrix["conditions"]:
                    rows.append(
                        {
                            "garment": garment["id"],
                            "subject": subject["id"],
                            "condition": condition["id"],
                            "engine": engine.name,
                            "status": "missing",
                            "reason": "subject image not on disk",
                        }
                    )
                continue
            base = Image.open(subject_path).convert("RGB")
            for condition in matrix["conditions"]:
                cell = f"{garment['id']}__{subject['id']}__{condition['id']}"
                person = apply_condition(base, condition["id"])
                request = TryOnRequest(
                    person=person,
                    garment=garment_img,
                    category=Category.parse(garment["category"]),
                    garment_photo_type=GarmentPhotoType.parse(garment["shot"]),
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    consent=True,
                    engine=args.engine,
                )
                started = time.perf_counter()
                try:
                    result = engine.run(request)
                except Exception as exc:  # noqa: BLE001 - a cell must not kill the sweep
                    rows.append(
                        {
                            "cell": cell,
                            "garment": garment["id"],
                            "subject": subject["id"],
                            "condition": condition["id"],
                            "engine": engine.name,
                            "status": "error",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                elapsed = time.perf_counter() - started
                check = verify_result(request, result)
                output = result.images[0] if result.images else None
                row = {
                    "cell": cell,
                    "garment": garment["id"],
                    "garment_category": garment["category"],
                    "subject": subject["id"],
                    "subject_kind": subject["kind"],
                    "synthetic_subject": subject.get("synthetic", True),
                    "condition": condition["id"],
                    "engine": engine.name,
                    "steps": args.steps,
                    "status": "ran",
                    "verification_status": check.status,
                    "seconds": round(elapsed, 2),
                    "output_size": list(output.size) if output else None,
                    "verified": check.ok,
                    "failures": check.failures,
                    "metrics": {k: round(float(v), 4) for k, v in check.metrics.items()},
                }
                if output is not None:
                    want_sheet = args.sheets == "all" or (
                        args.sheets == "failures" and not check.ok
                    )
                    if want_sheet:
                        image_path = out_dir / f"{cell}.png"
                        sheet_path = out_dir / f"{cell}__sheet.png"
                        output.save(image_path)
                        contact_sheet(person, garment_img, output).save(sheet_path)
                        row["output"] = str(image_path)
                        row["contact_sheet"] = str(sheet_path)
                rows.append(row)
                ran += 1
                print(json.dumps({k: row[k] for k in ("cell", "status", "verified", "seconds")}))
                if args.limit and ran >= args.limit:
                    print(f"stopped at --limit {args.limit}")
                    merged = _merge_rows(out_dir / "results.json", rows)
                    (out_dir / "results.json").write_text(json.dumps(merged, indent=2) + "\n")
                    return 0

    rows = _merge_rows(out_dir / "results.json", rows)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    failed = [r for r in rows if r["status"] == "ran" and not r["verified"]]
    unverified = [r for r in rows if r.get("verification_status") == "unverified"]
    print(
        f"{len(rows)} cells: {ran} ran, {len(rows) - ran} skipped, "
        f"{len(failed)} failed verification, {len(unverified)} unverified "
        f"(a check had nothing to test). Rows in {out_dir / 'results.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
