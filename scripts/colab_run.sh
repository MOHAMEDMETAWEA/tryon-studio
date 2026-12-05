#!/usr/bin/env bash
# Everything a free Colab T4 needs, from a cold start, in one command.
#
#   STEPS=30 bash scripts/colab_run.sh
#
# Installs the engine, downloads the weights once, asserts the engine really
# loads, renders the six benchmark pairs timed, and zips the output so it can be
# downloaded from the session's file browser. No OAuth grant is involved.
# Fails loudly: no step is allowed to pass while doing nothing.
set -euo pipefail

STEPS="${STEPS:-30}"
REPO="${REPO:-/content/tryon-studio}"
OUT="${OUT:-/content/tryon-colab}"

cd "$REPO"

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "NO GPU VISIBLE. In Colab: Runtime > Change runtime type > T4 GPU, then run again."
  exit 1
}

echo "== install =="
python -m pip install -q --upgrade pip
pip install -q -e ".[fashn]"
pip uninstall -y onnxruntime-gpu >/dev/null 2>&1 || true
pip install -q onnxruntime
pip install -q "fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5.git"

echo "== weights (once per session) =="
python scripts/download_weights.py --weights-dir weights

echo "== assert the engine is importable and the weights are there =="
python - <<'PY'
import json, subprocess, sys
out = subprocess.run(["tryon-studio", "--list-engines"], capture_output=True, text=True)
print(out.stdout, out.stderr)
engines = json.loads(out.stdout)
if not engines["fashn"]["available"]:
    sys.exit(f"fashn engine not available: {engines['fashn']['reason']}")
print("fashn engine available")
PY

echo "== render: six pairs at $STEPS steps, timed =="
mkdir -p "$OUT"
/usr/bin/time -v python scripts/benchmark.py --engine fashn --steps "$STEPS" \
  --pairs examples/pairs.json --out "$OUT/bench-$STEPS"

echo "== what came out =="
cat "$OUT/bench-$STEPS/results.md"

# One zip for the session's file browser: Files > content > tryon-colab > download.
cd "$OUT"
zip -q -r "/content/tryon-colab-$STEPS-steps.zip" "bench-$STEPS"
echo "zip: /content/tryon-colab-$STEPS-steps.zip"
ls -la /content/tryon-colab-$STEPS-steps.zip
