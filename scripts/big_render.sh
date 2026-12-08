#!/usr/bin/env bash
# One 768x1024 render on a Colab T4, with no install stage at all.
#
# The venv at /content/py311 is built by scripts/colab_probe.sh on the first run
# of a session; this script only uses it. If the interpreter or CUDA is missing it
# stops and says so - it never installs, because a surprise install on a shared
# free GPU session is what ate a whole session's window once already.
set -euo pipefail

PY="${PY:-/content/py311/bin/python}"
REPO="${REPO:-/content/tryon-studio}"

echo "== interpreter =="
"$PY" -c "import sys; print(sys.executable); print('python', sys.version.split()[0])"

echo "== torch =="
if ! "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu'); assert torch.cuda.is_available()"; then
  echo "FAIL: torch or CUDA is not available in $PY. No install in this run."
  exit 2
fi

echo "== weights =="
ls -l "$REPO/weights" 2>/dev/null | head -5 || echo "no weights directory"

echo "== 768x1024 render =="
cd "$REPO"
export MPLBACKEND=Agg
export PYTHONPATH="$REPO/src"
"$PY" scripts/render_size.py \
  --pair "${PAIR:-t-shirt}" --width "${WIDTH:-768}" --height "${HEIGHT:-1024}" \
  --steps "${STEPS:-30}" --guidance "${GUIDANCE:-1.5}" --seed 42 \
  --out "${OUT:-/content/tryon-colab/big}"
