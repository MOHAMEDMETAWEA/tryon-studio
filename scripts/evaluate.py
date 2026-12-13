"""Command line for the evaluation sheet.

    python scripts/evaluate.py --bench bench/fashn --pairs examples/pairs.json \
        --out docs/evaluation.md

The measurements live in ``tryon_studio.evaluation``; this file only reads the
benchmark directory and writes the sheet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from tryon_studio.evaluation import render_markdown, score_pair
from tryon_studio.sheet import append_run, build_run, provenance, render_history


def _output_for(bench: Path, name: str) -> Path | None:
    """Find a pair's render.

    Two layouts exist: a flat ``bench/<pair>.png`` from the earliest runs, and the
    run-directory layout ``bench/<run-id>/<pair>_s<steps>_g<guidance>_seed<seed>.png``
    that ``scripts/benchmark.py`` writes now. Read both, newest run first, so the
    two scripts compose.
    """
    flat = bench / f"{name}.png"
    if flat.exists():
        return flat
    candidates = sorted(
        (p for run in bench.iterdir() if run.is_dir() for p in run.glob(f"{name}_s*.png")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, help="benchmark output directory")
    parser.add_argument("--pairs", default="examples/pairs.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine", default=None)
    parser.add_argument(
        "--notes",
        default=None,
        help="JSON file mapping pair name to a hand-written visual verdict",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="write downscaled copies of each output here and link them in the sheet",
    )
    parser.add_argument(
        "--history",
        default=None,
        help="JSON history to append this run to; the sheet is then rendered append-only",
    )
    args = parser.parse_args()

    bench = Path(args.bench)
    pairs = json.loads(Path(args.pairs).read_text())
    results_path = bench / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    engine = args.engine or (results[0]["engine"] if results else bench.name)

    scores = []
    for pair in pairs:
        output = _output_for(bench, pair["name"])
        if output is None:
            continue
        scores.append(score_pair(pair, output, pair.get("garment_shot", "flat-lay")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    image_dir = Path(args.image_dir) if args.image_dir else None
    if image_dir:
        image_dir.mkdir(parents=True, exist_ok=True)
        for score in scores:
            source = Path(score.output)
            image = Image.open(source).convert("RGB")
            if image.width > 700:
                image = image.resize(
                    (700, round(image.height * 700 / image.width)), Image.Resampling.LANCZOS
                )
            image.save(image_dir / f"{score.pair}.png", optimize=True)
    notes = json.loads(Path(args.notes).read_text()) if args.notes else None
    prov = provenance(Path(__file__).resolve().parents[1])
    if args.history:
        runs = append_run(args.history, build_run(scores, engine, prov))
        out.write_text(render_history(runs, engine))
    else:
        out.write_text(
            render_markdown(
                scores,
                pairs,
                engine,
                image_dir.name if image_dir else "images",
                notes,
                prov,
            )
        )
    payload = [
        {
            "pair": s.pair,
            "category": s.category,
            "ok": s.ok,
            "criteria": [c.__dict__ for c in s.criteria],
        }
        for s in scores
    ]
    payload_path = out.with_suffix(".json")
    if args.history and payload_path.resolve() == Path(args.history).resolve():
        # Never let the per-pair payload overwrite the run history: the history is append-only.
        payload_path = out.with_suffix(".payload.json")
    payload_path.write_text(json.dumps(payload, indent=2))
    print(
        f"wrote {out} ({len(scores)} pairs, {sum(1 for s in scores if s.ok)} passing) "
        f"at {prov['commit']}{' dirty' if prov['dirty'] else ''}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
