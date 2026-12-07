#!/usr/bin/env bash
# A short GPU session with one job: prove the parser-free FASHN path renders, and
# optionally run a small sweep, without touching the NVIDIA-licensed parser.
#
#   MODE=probe bash scripts/colab_probe.sh
#   MODE=sweep PAIRS=t-shirt,formal-shirt STEPS="20 30" GUIDANCE="1.0 1.5" \
#       bash scripts/colab_probe.sh
#
# Fails loudly. Every assertion here has to be able to fail, or it proves nothing.
set -euo pipefail

# Absolute path to this script, captured before anything changes directory: the
# bootstrap below re-runs it from a different working directory.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# fashn_vton imports matplotlib, and Colab exports a notebook-only backend that
# does not exist inside a plain environment: without this, `import fashn_vton`
# fails with a matplotlib backend error that looks like a missing package.
export MPLBACKEND=Agg

# Colab's newest runtimes ship Python 3.13, where the FASHN dependency chain does
# not install. Rather than fight that, this script builds its own Python 3.11
# environment with micromamba and re-runs itself inside it. Same machine, same
# GPU, an interpreter the stack supports.
PYVER="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "${PY311_READY:-0}" != "1" ] && [ "$PYVER" = "3.13" -o "${FORCE_PY311:-0}" = "1" ]; then
  ENV_PREFIX="${ENV_PREFIX:-/content/py311}"
  if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    echo "== python $PYVER found; building a python 3.11 environment =="
    mkdir -p /content/mm
    cd /content/mm
    if [ ! -x /content/mm/bin/micromamba ]; then
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
    fi
    export MAMBA_ROOT_PREFIX=/content/mm
    /content/mm/bin/micromamba create -y -p "$ENV_PREFIX" -c conda-forge python=3.11 pip \
      > /tmp/mm-create.log 2>&1 || { tail -20 /tmp/mm-create.log; exit 1; }
  fi
  echo "== re-running inside $ENV_PREFIX =="
  export PY311_READY=1
  export PATH="$ENV_PREFIX/bin:$PATH"
  exec bash "$SELF" "$@"
fi
echo "== python $PYVER =="

MODE="${MODE:-probe}"
REPO="${REPO:-/content/tryon-studio}"
OUT="${OUT:-/content/tryon-colab}"
STEPS="${STEPS:-8}"
PAIRS="${PAIRS:-t-shirt}"
GUIDANCE="${GUIDANCE:-1.0 1.5}"
# Where to copy each finished image, so a dead session does not take the renders
# with it. In Colab: /content/drive/MyDrive/tryon-bench (after mounting Drive).
MIRROR="${MIRROR:-}"

cd "$REPO"

echo "== GPU =="
HAVE_GPU=0
if nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; then
  HAVE_GPU=1
elif [ "${ALLOW_CPU:-0}" = "1" ]; then
  # Colab's free GPU quota is per account and can refuse a session for days. The
  # engine still runs on CPU: minutes per step instead of seconds, but a real
  # generated image rather than the warp-and-blend baseline. Opting in explicitly
  # so a CPU run is never mistaken for a GPU run in the timings.
  echo "no GPU visible; ALLOW_CPU=1 so this run continues on CPU"
else
  echo "NO GPU VISIBLE. Runtime > Change runtime type > T4 GPU, then run again."
  echo "(or re-run with ALLOW_CPU=1 to render on CPU, slowly)"
  exit 1
fi

echo "== install =="
python -m pip install -q --upgrade pip
if [ "$HAVE_GPU" = "1" ]; then
  # The CUDA build of torch, explicitly: the default wheel is CPU-only and would
  # make the GPU look absent.
  python -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121
else
  # CPU wheel, not the 2 GB CUDA one: on a CPU runtime the CUDA build downloads
  # for nothing and then fails to find a device.
  python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -q -e ".[fashn]"
if [ "$HAVE_GPU" = "1" ]; then
  # On a CUDA box the GPU build of onnxruntime is the one that keeps pose
  # detection on the GPU. Swapping it for the CPU build silently slows DWPose down.
  pip install -q onnxruntime-gpu
else
  pip install -q onnxruntime
fi
pip install -q "fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5.git"
# The dependency chain pulls opencv 5.x, whose headless build has no
# CascadeClassifier: detect_faces then returns nothing and the face check can only
# report unverified. Pin a build that has objdetect so the check actually runs.
pip install -q "opencv-python-headless<5"
python -c "import cv2; print('opencv', cv2.__version__, 'face cascade:', hasattr(cv2, 'CascadeClassifier'))"

echo "== the parser package must not be needed at all =="
if python -c "import fashn_human_parser" 2>/dev/null; then
  echo "fashn_human_parser is installed; uninstalling so the probe proves the path works without it"
  pip uninstall -y fashn-human-parser >/dev/null 2>&1 || true
fi
if python -c "import fashn_human_parser" 2>/dev/null; then
  echo "FAIL: fashn_human_parser is still importable; the licence claim cannot be tested"
  exit 1
fi
echo "ok: fashn_human_parser is not installed"

echo "== weights =="
python scripts/download_weights.py --weights-dir weights

if [ "$MODE" = "big" ]; then
  echo "== torch check, before anything else =="
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available(), 'no CUDA'"
  echo "== 768x1024 render: time and peak VRAM =="
  WIDTH="${WIDTH:-768}"
  HEIGHT="${HEIGHT:-1024}"
  PAIR="${PAIR:-tee}"
  python scripts/render_size.py --pair "$PAIR" --width "$WIDTH" --height "$HEIGHT" \
    --steps "$STEPS" --guidance "${BIG_GUIDANCE:-1.5}" --seed 42 --out "${OUT}/big"
  exit 0
fi

if [ "$MODE" = "probe" ] || [ "$MODE" = "both" ]; then
  echo "== probe: one pair, parser-free =="
  python - <<'PY'
import sys, time
from PIL import Image
from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import get_engine

engine = get_engine("fashn")
ok, reason = engine.available()
if not ok:
    sys.exit(f"fashn not available: {reason}")

request = TryOnRequest(
    person=Image.open("examples/person_generated.png").convert("RGB"),
    garment=Image.open("examples/garment_flatlay_generated.png").convert("RGB"),
    category=Category.TOPS,
    garment_photo_type=GarmentPhotoType.FLAT_LAY,
    steps=8,
    guidance_scale=1.5,
    seed=42,
    consent=True,
    engine="fashn",
)
started = time.perf_counter()
result = engine.run(request)
elapsed = time.perf_counter() - started
out = "/content/probe-parser-free.png"
result.images[0].save(out)
print(f"RENDER OK: {out} {result.images[0].size} in {elapsed:.1f} s")

# The claim, checked after the render: nothing pulled the NVIDIA parser in.
import types

loaded = [mod for name, mod in sys.modules.items() if "human_parser" in name]
foreign = [mod for mod in loaded if not getattr(mod, "__is_tryon_studio_shim__", False)]
if foreign:
    sys.exit(f"FAIL: the real parser package was imported: {[m.__name__ for m in foreign]}")
if not loaded:
    sys.exit("FAIL: no parser module at all - the shim was never installed, so this proves nothing")
print(f"ok: the only parser module loaded is our shim ({loaded[0].__name__})")

# A base64 thumbnail at native size, so the render can be looked at without a token or a
# file browser: 256 px wide JPEG is a few kilobytes of text.
import base64, io

thumb = result.images[0].copy()
thumb.thumbnail((576, 576))
buffer = io.BytesIO()
thumb.save(buffer, format="JPEG", quality=80)
print("THUMBNAIL_B64:" + base64.b64encode(buffer.getvalue()).decode())
print("ok: no human-parser module was imported during a real render")
PY
  cp /content/probe-parser-free.png "$OUT/probe-parser-free.png" 2>/dev/null || {
    mkdir -p "$OUT"; cp /content/probe-parser-free.png "$OUT/probe-parser-free.png";
  }
fi

if [ "$MODE" = "sweep" ] || [ "$MODE" = "both" ]; then
  echo "== sweep: pairs=$PAIRS steps=$STEPS guidance=$GUIDANCE =="
  # shellcheck disable=SC2086
  python scripts/benchmark.py --engine fashn --pairs examples/pairs.json \
    --out "$OUT/bench-sweep" --only "$PAIRS" --steps $STEPS --guidance-scales $GUIDANCE --seeds 42 \
    ${MIRROR:+--mirror-dir "$MIRROR"}
  cat "$OUT/bench-sweep/results.md" || true

  # The images have to come out of the session with no token and no file browser:
  # a 256 px JPEG in base64 is a few kilobytes of text in the cell output, and it
  # is the only copy that survives if the runtime dies.
  python - <<'PYTHON_THUMBS'
import base64, io, glob, os
from PIL import Image
paths = sorted(glob.glob(os.environ.get("OUT", "/content/tryon-colab") + "/bench-sweep/**/*.png", recursive=True))
if not paths:
    print("NO IMAGES FOUND under", os.environ.get("OUT", "/content/tryon-colab"))
for path in paths:
    im = Image.open(path).convert("RGB")
    im.thumbnail((576, 576))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    print("THUMBNAIL_B64:" + os.path.basename(path) + ":" + base64.b64encode(buf.getvalue()).decode())
print("images:", len(paths))
PYTHON_THUMBS
fi

echo "== push the result out of the session =="
if [ -n "${GH_TOKEN:-}" ]; then
  git config user.email "colab@tryon-studio.local"
  git config user.name "colab"
  rm -rf colab-results
  mkdir -p colab-results
  cp -r "$OUT" colab-results/ 2>/dev/null || true
  git checkout -q -B colab-results
  git add -f colab-results
  git commit -q -m "colab: $MODE result" || echo "nothing new to commit"
  git push -q -f "https://x-access-token:${GH_TOKEN}@github.com/MOHAMEDMETAWEA/tryon-studio.git" colab-results
  echo "pushed to branch colab-results"
else
  echo "no GH_TOKEN: results stay in the session filesystem"
fi
