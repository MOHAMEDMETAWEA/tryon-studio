"""Two measurements the owner asked for, in one run.

1. Does the clean-up help? The same degraded photo rendered raw and rendered after
   `prepare_person`, with the engine's own metrics side by side.
2. Twenty different people, not two: twenty distinct real photographs, one garment,
   as photographed, and how many pass.

Usage:
    PYTHONPATH=src python3 scripts/measure_prep_and_people.py --out docs/prep-and-people-20261208.md
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import EngineFailed, get_engine
from tryon_studio.inputs import prepare_person
from tryon_studio.pipeline import verify_result

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_inputs import degrade  # noqa: E402

GARMENT = "/downloads/sweep/src/cloth_00035_00.jpg"
PICKS = [
    ("viton-00008", "blur", 3.0), ("viton-00008", "noise", 0.10),
    ("viton-00008", "lowres", 240.0), ("viton-00008", "gamma", 0.4),
    ("viton-00008", "crop", 0.25), ("viton-00008", "busy", 1.0),
]


def render(person: Image.Image, garment: Image.Image) -> tuple[str, dict, float]:
    engine = get_engine("composite")
    request = TryOnRequest(
        person=person, garment=garment, category=Category.parse("tops"),
        garment_photo_type=GarmentPhotoType.parse("flat-lay"), steps=8,
        guidance_scale=1.5, consent=True, engine="composite",
    )
    import time

    started = time.perf_counter()
    try:
        result = engine.run(request)
    except EngineFailed as exc:
        return f"refused: {exc}", {}, time.perf_counter() - started
    check = verify_result(request, result)
    return check.status, check.metrics, time.perf_counter() - started


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/prep-and-people-20261208.md")
    args = ap.parse_args()
    garment = Image.open(GARMENT).convert("RGB")
    cfg = json.loads(Path("/downloads/sweep/sweep.json").read_text())
    subjects = {s["id"]: s for s in cfg["subjects"]}

    lines = ["# Clean-up, and twenty people (8 December 2026)", "",
             "Produced by `scripts/measure_prep_and_people.py`.", "",
             "## Does the clean-up help? Same photo, raw and prepared", "",
             "| photo | degradation | raw: status / coverage / delta / sharpness "
             "| prepared | steps |",
             "| --- | --- | --- | --- | --- |"]
    prep_rows = []
    for sid, kind, strength in PICKS:
        base = Image.open(subjects[sid]["path"])
        img = degrade(base, kind, strength)
        s1, m1, _ = render(img, garment)
        prepared, steps = prepare_person(img, lighting=True)
        s2, m2, _ = render(prepared, garment)
        def fmt(s, m):
            return (
                f"{s} / {m.get('torso_coverage', 0):.3f} / "
                f"{m.get('torso_mean_delta', 0):.0f} / {m.get('sharpness', 0):.0f}"
            )

        lines.append(
            f"| {sid} | {kind} {strength} | {fmt(s1, m1)} | {fmt(s2, m2)} "
            f"| {','.join(steps)} |"
        )
        prep_rows.append((s1, s2))

    # Twenty different people, as photographed.
    people = sorted(glob.glob("/downloads/sweep/src/image_*.jpg"))[:20]
    lines += [
        "",
        "## Twenty different people",
        "",
        "One garment (VITON-HD cloth 00035_00, tops, flat-lay), each photograph as it is.",
        "",
        "| # | photo | status | torso coverage | seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    statuses = []
    for i, path in enumerate(people, 1):
        person = Image.open(path).convert("RGB")
        status, metrics, seconds = render(person, garment)
        statuses.append(status)
        lines.append(f"| {i} | {Path(path).name} | {status} | "
                     f"{metrics.get('torso_coverage', 0):.3f} | {seconds:.2f} |")
    passed = sum(1 for s in statuses if s == "pass")
    lines += ["", f"**{passed} of {len(people)} passed the engine's mechanical check.**", ""]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-6:]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
