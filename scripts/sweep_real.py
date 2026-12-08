"""Run the real-photo coverage sweep on one engine and write a row per cell.

Every cell is a (person, garment, condition) triple. The person photos are real
photographs from the VITON-HD test split (CC-BY-4.0); the garment images are
either the split's own garment photos or this repository's example inputs, and
each row names its source so a reader can tell which is which.

Rows are appended to a CSV as each cell finishes, so a killed run keeps its work
and a rerun resumes. Output images and contact sheets are written next to it.

Usage:
    python run_sweep.py --engine composite --out /downloads/sweep/out
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import get_engine
from tryon_studio.pipeline import verify_result

FIELDS = [
    "cell", "subject", "subject_pose", "subject_build", "subject_skin", "subject_source",
    "garment", "garment_category", "garment_shot", "garment_source",
    "condition", "engine", "status", "seconds", "verification_status", "verified",
    "failures", "output_size", "note",
]


def apply_condition(img: Image.Image, condition: str) -> Image.Image:
    """The same deterministic transforms scripts/matrix.py uses, so the two agree."""
    arr = np.array(img.convert("RGB"))
    if condition in ("as-shot", "as-photographed"):
        return img
    if condition == "low-light":
        dim = (arr * 0.45).astype(np.uint8)
        rng = np.random.default_rng(7)
        noise = rng.integers(-12, 12, dim.shape, dtype=np.int16)
        return Image.fromarray(np.clip(dim.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    if condition == "phone-quality":
        small = cv2.resize(
            arr,
            (arr.shape[1] // 2, arr.shape[0] // 2),
            interpolation=cv2.INTER_AREA,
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
        bg = np.abs(arr.astype(np.int16) - arr[2, 2].astype(np.int16)).sum(axis=2) < 24
        out[bg] = pattern[bg]
        return Image.fromarray(out)
    if condition == "three-quarter":
        h, w = arr.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), 12.0, 1.0)
        return Image.fromarray(cv2.warpAffine(arr, matrix, (w, h), borderValue=(235, 237, 240)))
    if condition == "seated":
        h, w = arr.shape[:2]
        out = arr.copy()
        out[int(h * 0.82):] = (235, 237, 240)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="composite")
    ap.add_argument("--out", default="/downloads/sweep/out")
    ap.add_argument("--config", default="/downloads/sweep/sweep.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    csv_path = out / "sweep.csv"

    done: set[str] = set()
    if csv_path.exists():
        with csv_path.open() as fh:
            done = {row["cell"] for row in csv.DictReader(fh)}

    engine = get_engine(args.engine)
    available, reason = engine.available()
    if not available:
        raise SystemExit(f"engine {args.engine} unavailable: {reason}")

    subjects = {s["id"]: s for s in cfg["subjects"]}
    garments = {g["id"]: g for g in cfg["garments"]}

    cells: list[tuple[dict, dict, str]] = []
    for g in cfg["garments"]:
        for s in cfg["subjects"]:
            cells.append((s, g, "as-shot"))
    block = cfg["condition_block"]
    for cid in block["conditions"]:
        for gid in block["garments"]:
            for sid in block["subjects"]:
                cells.append((subjects[sid], garments[gid], cid))

    new_file = not csv_path.exists()
    fh = csv_path.open("a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        fh.flush()

    ran = 0
    for subject, garment, condition in cells:
        cell = f"{garment['id']}__{subject['id']}__{condition}"
        if cell in done:
            continue
        row = {
            "cell": cell,
            "subject": subject["id"],
            "subject_pose": subject["pose"],
            "subject_build": subject["build"],
            "subject_skin": subject["skin"],
            "subject_source": subject["source"],
            "garment": garment["id"],
            "garment_category": garment["category"],
            "garment_shot": garment["shot"],
            "garment_source": garment["source"],
            "condition": condition,
            "engine": engine.name,
        }
        try:
            base = Image.open(subject["path"]).convert("RGB")
            garment_img = Image.open(garment["path"]).convert("RGB")
            person = apply_condition(base, condition)
            request = TryOnRequest(
                person=person,
                garment=garment_img,
                category=Category.parse(garment["category"]),
                garment_photo_type=GarmentPhotoType.parse(garment["shot"]),
                steps=8,
                guidance_scale=1.5,
                consent=True,
                engine=args.engine,
            )
            started = time.perf_counter()
            result = engine.run(request)
            seconds = round(time.perf_counter() - started, 2)
            check = verify_result(request, result)
            output = result.images[0] if result.images else None
            row.update(
                status="ran",
                seconds=seconds,
                verification_status=check.status,
                verified=bool(check.ok),
                failures="; ".join(check.failures) if check.failures else "",
                output_size=f"{output.size[0]}x{output.size[1]}" if output else "",
                note="",
            )
            if output is not None:
                output.save(out / f"{cell}.png")
                contact_sheet(person, garment_img, output).save(out / "sheets" / f"{cell}.png")
        except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the sweep
            row.update(status="error", seconds="", verification_status="", verified=False,
                       failures="", output_size="", note=f"{type(exc).__name__}: {exc}")
        writer.writerow(row)
        fh.flush()
        ran += 1
        print(f"{ran:4d} {row['status']:5s} {row['seconds']!s:>6s}s "
              f"{row['verification_status']:>10s} {cell}", flush=True)
        if args.limit and ran >= args.limit:
            print(f"stopped at --limit {args.limit}", flush=True)
            break

    fh.close()
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
