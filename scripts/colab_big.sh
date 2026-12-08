#!/usr/bin/env bash
# One 768x1024 render with the numbers a report is allowed to quote.
#
#   bash scripts/colab_big.sh
#
# Wall-clock seconds, peak CUDA allocation (max_memory_allocated after
# reset_peak_memory_stats), the resolution the image actually came out at, and the
# GPU from nvidia-smi. No install: scripts/colab_build.sh does that once per session.
set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/content/py311}"
REPO="${REPO:-/content/tryon-studio}"

export PATH="$ENV_PREFIX/bin:$PATH"
export MPLBACKEND=Agg
export PYTHONPATH="$REPO/src"
cd "$REPO"

echo "== interpreter and GPU =="
python -c "import sys, torch; print(sys.executable, sys.version.split()[0]); print('torch', torch.__version__); assert torch.cuda.is_available(), 'CUDA not available'; print('cuda ok', torch.cuda.get_device_name(0))" || {
  echo "FAIL: torch or CUDA missing. Run scripts/colab_build.sh first."
  exit 2
}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== render =="
python scripts/render_size.py \
  --pair "${PAIR:-t-shirt}" --width "${WIDTH:-768}" --height "${HEIGHT:-1024}" \
  --steps "${STEPS:-30}" --guidance "${GUIDANCE:-1.5}" --seed 42 \
  --out "${OUT:-/content/tryon-colab/big}"
