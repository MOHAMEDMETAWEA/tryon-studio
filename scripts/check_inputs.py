"""Graded degradation suite for the input gate, measured rather than asserted.

Each real photograph is degraded at named, increasing levels of one kind of phone
damage, so the table shows the level at which the gate stops accepting it and the
level at which a render stops passing its own checks. The file is rewritten after
every row, so a killed run keeps what it measured.

Usage:
    PYTHONPATH=src python3 scripts/check_inputs.py --part persons --out docs/input-gate-20261208.md
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import EngineFailed, get_engine
from tryon_studio.inputs import (
    assess_garment,
    assess_person,
    prepare_garment,
    prepare_person,
    segment_garment,
)
from tryon_studio.pipeline import verify_result

SWEEP = Path("/downloads/sweep/sweep.json")

# (kind, label, strength). Ordered by strength within a kind so the table reads as a ramp.
GRADES = [
    ("blur", "blur sigma 0.5", 0.5), ("blur", "blur sigma 1.0", 1.0),
    ("blur", "blur sigma 2.0", 2.0), ("blur", "blur sigma 3.0", 3.0),
    ("noise", "ISO noise 0.02", 0.02), ("noise", "ISO noise 0.05", 0.05),
    ("noise", "ISO noise 0.10", 0.10), ("noise", "ISO noise 0.15", 0.15),
    ("gamma", "dark gamma 0.4", 0.4), ("gamma", "bright gamma 2.2", 2.2),
    ("jpeg", "JPEG q70", 70), ("jpeg", "JPEG q50", 50), ("jpeg", "JPEG q30", 30),
    ("rotate", "rotate +10 deg", 10.0),
    ("crop", "crop 10% each edge", 0.10), ("crop", "crop 25% each edge", 0.25),
    ("busy", "busy room background", 1.0),
    ("lowres", "240p then upscaled", 240.0),
]


def degrade(img: Image.Image, kind: str, strength: float) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    if kind == "blur":
        return Image.fromarray(cv2.GaussianBlur(arr, (0, 0), strength))
    if kind == "noise":
        rng = np.random.default_rng(11)
        noise = rng.normal(0, strength * 255, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    if kind == "gamma":
        lut = np.array(
            [((i / 255.0) ** (1.0 / strength)) * 255 for i in range(256)]
        ).astype(np.uint8)
        return Image.fromarray(cv2.LUT(arr, lut))
    if kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(strength))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "rotate":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), strength, 1.0)
        return Image.fromarray(cv2.warpAffine(arr, m, (w, h), borderValue=(235, 237, 240)))
    if kind == "crop":
        dx, dy = int(w * strength), int(h * strength)
        return Image.fromarray(arr[dy : h - dy, dx : w - dx])
    if kind == "busy":
        yy, xx = np.mgrid[0:h, 0:w]
        pattern = np.stack([
            (110 + 70 * np.sin(xx / 14.0)).astype(np.uint8),
            (120 + 60 * np.sin((xx + yy) / 19.0)).astype(np.uint8),
            (100 + 70 * np.cos(yy / 11.0)).astype(np.uint8),
        ], axis=-1)
        out = arr.copy()
        bg = np.abs(arr.astype(np.int16) - arr[2, 2].astype(np.int16)).sum(axis=2) < 26
        out[bg] = pattern[bg]
        return Image.fromarray(out)
    if kind == "lowres":
        scale = strength / min(h, w)
        small = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
    raise SystemExit(f"unknown kind {kind}")


def render_status(person: Image.Image, garment: Image.Image) -> tuple[str, str]:
    engine = get_engine("composite")
    try:
        request = TryOnRequest(
            person=person, garment=garment, category=Category.parse("tops"),
            garment_photo_type=GarmentPhotoType.parse("flat-lay"), steps=8,
            guidance_scale=1.5, consent=True, engine="composite",
        )
        started = time.perf_counter()
        result = engine.run(request)
        seconds = f"{time.perf_counter() - started:.2f}"
        return verify_result(request, result).status, seconds
    except EngineFailed as exc:
        return f"refused: {str(exc).split('.')[0][:60]}", ""


def write(path: Path, garment_rows: list[dict], person_rows: list[dict]) -> None:
    lines = [
        "# Input gate and clean-up, measured (8 December 2026)",
        "",
        "Produced by `scripts/check_inputs.py`. People are real photographs from the",
        "VITON-HD test split (CC-BY-4.0); each row names the degradation and its strength,",
        "so the table shows the level at which the gate stops accepting a photo.",
        "",
        "The rule the gate follows: a photo it cannot use is refused with a reason, not",
        "rendered badly.",
        "",
        "## Garment segmentation",
        "",
        "| garment | strategy | box coverage before | after clean-up | gate | blocking | steps |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in garment_rows:
        lines.append(
            f"| {r['id']} | {r['strategy']} | {r['before']:.0%} | {r['after']:.0%} | "
            f"{'pass' if r['ok'] else 'REFUSED'} | {r['blocking']} | {r['steps']} |"
        )
    lines += [
        "",
        "## Person gate across degradation levels",
        "",
        "| photo | degradation | gate | blocking | warnings | steps | render | seconds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in person_rows:
        lines.append(
            f"| {r['subject']} | {r['degradation']} | {'pass' if r['ok'] else 'REFUSED'} | "
            f"{r['blocking']} | {r['warnings']} | {r['steps']} | {r['render']} | {r['seconds']} |"
        )
    if person_rows:
        refused = sum(1 for r in person_rows if not r["ok"])
        passed = sum(1 for r in person_rows if r["render"] == "pass")
        lines += ["", f"{len(person_rows)} degraded photos: {refused} refused by the gate, "
                      f"{passed} rendered and passed verification."]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("garments", "persons", "all"), default="all")
    ap.add_argument("--out", default="docs/input-gate-20261208.md")
    ap.add_argument("--max-photos", type=int, default=3)
    args = ap.parse_args()
    cfg = json.loads(SWEEP.read_text())
    out = Path(args.out)
    garment_rows: list[dict] = []
    person_rows: list[dict] = []

    if args.part in ("garments", "all"):
        for g in cfg["garments"]:
            img = Image.open(g["path"])
            mask, strategy, before = segment_garment(img)
            report = assess_garment(img)
            prepared, steps = prepare_garment(img)
            _, _, after = segment_garment(prepared)
            garment_rows.append(dict(id=g["id"], strategy=strategy, before=before, after=after,
                                     ok=report["ok"], blocking=",".join(report["blocking"]) or "-",
                                     steps=",".join(steps)))
            write(out, garment_rows, person_rows)
            print(f"garment {g['id']}: {strategy} {before:.0%} -> {after:.0%}", flush=True)

    if args.part in ("persons", "all"):
        garment = Image.open("/downloads/sweep/src/cloth_00035_00.jpg").convert("RGB")
        for subject in cfg["subjects"][: args.max_photos]:
            base = Image.open(subject["path"])
            for kind, label, strength in GRADES:
                img = degrade(base, kind, strength)
                report = assess_person(img)
                prepared, steps = prepare_person(img)
                status, seconds = render_status(prepared, garment)
                person_rows.append(dict(
                    subject=subject["id"], degradation=label, ok=report["ok"],
                    blocking=",".join(report["blocking"]) or "-",
                    warnings=",".join(
                        c["key"] for c in report["checks"] if c["severity"] == "warn"
                    ) or "-",
                    steps=",".join(steps), render=status, seconds=seconds,
                ))
                write(out, garment_rows, person_rows)
                verdict = "pass" if report["ok"] else "REFUSED"
                print(f"{subject['id']} {label}: gate={verdict} render={status}", flush=True)

    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
