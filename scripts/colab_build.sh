#!/usr/bin/env bash
# Everything a fresh Colab runtime needs, in one command, with a timing per stage.
#
#   bash scripts/colab_build.sh
#
# A free Colab runtime does not survive a disconnect (docs/colab-session-lifetime.md),
# so a new session always pays for this build. The stage stamps are there so the
# next plan can quote a real number instead of a guess.
set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/content/py311}"
REPO="${REPO:-/content/tryon-studio}"
STARTED=$(date +%s)
stamp() { echo "== $1: $(( $(date +%s) - STARTED ))s =="; }

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
  echo "FAIL: no GPU visible; Runtime > Change runtime type > T4 GPU"
  exit 1
}

echo "== repo =="
if [ ! -d "$REPO/.git" ]; then
  git clone -q -b main https://github.com/MOHAMEDMETAWEA/tryon-studio "$REPO"
fi
stamp "repo"

echo "== python 3.11 environment =="
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  mkdir -p /content/mm
  cd /content/mm
  if [ ! -x /content/mm/bin/micromamba ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
  fi
  export MAMBA_ROOT_PREFIX=/content/mm
  /content/mm/bin/micromamba create -y -p "$ENV_PREFIX" -c conda-forge python=3.11 pip \
    > /tmp/mm-create.log 2>&1 || { tail -20 /tmp/mm-create.log; exit 1; }
fi
stamp "venv"

export PATH="$ENV_PREFIX/bin:$PATH"
export MPLBACKEND=Agg
cd "$REPO"

python -m pip install -q --upgrade pip
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121
stamp "torch"

python -m pip install -q -e ".[fashn]"
python -m pip install -q onnxruntime-gpu
python -m pip install -q "fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5.git"
python -m pip install -q "opencv-python-headless<5"
stamp "deps"

echo "== the interpreter that will render =="
python -c "import sys, torch, cv2; print(sys.executable, sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu'); print('opencv', cv2.__version__, 'face cascade:', hasattr(cv2, 'CascadeClassifier'))"

echo "== weights =="
python scripts/download_weights.py --weights-dir weights
stamp "weights"

echo "BUILD OK: $(( $(date +%s) - STARTED ))s total"
