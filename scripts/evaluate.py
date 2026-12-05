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

from tryon_studio.evaluation import render_markdown, score_pair


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, help="benchmark output directory")
    parser.add_argument("--pairs", default="examples/pairs.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine", default=None)
    args = parser.parse_args()

    bench = Path(args.bench)
    pairs = json.loads(Path(args.pairs).read_text())
    results_path = bench / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    engine = args.engine or (results[0]["engine"] if results else bench.name)

    scores = []
    for pair in pairs:
        output = bench / f"{pair['name']}.png"
        if not output.exists():
            continue
        scores.append(score_pair(pair, output, pair.get("garment_shot", "flat-lay")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(scores, pairs, engine))
    payload = [
        {
            "pair": s.pair,
            "category": s.category,
            "ok": s.ok,
            "criteria": [c.__dict__ for c in s.criteria],
        }
        for s in scores
    ]
    (out.with_suffix(".json")).write_text(json.dumps(payload, indent=2))
    print(f"wrote {out} ({len(scores)} pairs, {sum(1 for s in scores if s.ok)} passing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
