"""Download the FASHN VTON v1.5 weights into a local directory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()
    target = Path(args.weights_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is missing: pip install -e '.[fashn]'", file=sys.stderr)
        return 2
    path = snapshot_download(
        repo_id="fashn-ai/fashn-vton-1.5",
        local_dir=str(target),
        allow_patterns=["*.safetensors", "dwpose/*", "*.json", "*.yaml", "*.txt"],
    )
    print(f"weights in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
