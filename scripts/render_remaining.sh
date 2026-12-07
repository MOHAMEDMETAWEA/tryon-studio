#!/usr/bin/env bash
# The two pairs that have no real-engine render yet, as one command.
#
# Nothing else is missing: eight of the ten pairs in examples/pairs.json already
# have a FASHN render in app/gallery-real/ with its seconds recorded in the index.
# Both of these are the woman body, so they are also the first real test of a
# second body type through the engine.
#
# Usage, on any machine that has a GPU (Colab, Lightning Studio, a rented card):
#   bash scripts/render_remaining.sh
# Override the hardware-only bits with the same variables the probe already reads:
#   STEPS=30 GUIDANCE=1.5 OUT=/content/tryon-colab bash scripts/render_remaining.sh
#
# Refuses to run without a GPU: a CPU run takes minutes per step and its timing
# would be mistaken for a GPU number later.
set -euo pipefail
PAIRS="${PAIRS:-dress,woman-tee}"
STEPS="${STEPS:-30}"
GUIDANCE="${GUIDANCE:-1.5}"

if ! python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
  echo "no CUDA device visible; refusing to run (set ALLOW_CPU=1 and call colab_probe.sh directly if you really mean CPU)" >&2
  exit 2
fi

echo "== remaining coverage: pairs=$PAIRS steps=$STEPS guidance=$GUIDANCE =="
PAIRS="$PAIRS" STEPS="$STEPS" GUIDANCE="$GUIDANCE" MODE=sweep bash "$(dirname "$0")/colab_probe.sh"
echo
echo "== when it finishes: copy the images into app/gallery-real/, add their rows to"
echo "   app/gallery-real/index.json with the measured seconds, then run python -m pytest -q"
echo "   (tests/test_page_counts.py fails the build if the page prose and the table disagree)."
