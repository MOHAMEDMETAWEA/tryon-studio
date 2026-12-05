"""One-time weight download. This is the only step that touches the network.

    python scripts/download_weights.py --weights-dir weights

Downloads, once:
  * model.safetensors  - the try-on transformer (fashn-ai/fashn-vton-1.5)
  * DWPose ONNX models - pose detection (fashn-ai/DWPose)
  * FASHN human parser - NOT downloaded by default. It inherits NVIDIA's
    SegFormer licence and this project replaces it (see
    src/tryon_studio/engines/own_parser.py), so fetching its weights would be a
    licence problem with no benefit.

After this finishes, inference makes no outbound network calls: the pipeline
reads the local files. The human parser is skipped unless you ask for it with
--with-parser, which you should only do if you are running FASHN's own pipeline
directly rather than this repository's parser-free engine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRACKED: list[dict[str, str]] = []


def _record(repo: str, filename: str, path: str) -> None:
    TRACKED.append({"repo": repo, "file": filename, "path": path})


def download_tryon_model(weights_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    print("Downloading try-on weights (model.safetensors)...")
    path = hf_hub_download(
        repo_id="fashn-ai/fashn-vton-1.5",
        filename="model.safetensors",
        local_dir=str(weights_dir),
    )
    _record("fashn-ai/fashn-vton-1.5", "model.safetensors", path)
    return Path(path)


def download_dwpose(weights_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    target = weights_dir / "dwpose"
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        print(f"Downloading DWPose/{filename}...")
        path = hf_hub_download(repo_id="fashn-ai/DWPose", filename=filename, local_dir=str(target))
        _record("fashn-ai/DWPose", filename, path)
    return target


def download_human_parser() -> None:
    print("Caching the FASHN human parser weights...")
    from fashn_human_parser import FashnHumanParser

    FashnHumanParser(device="cpu")
    _record("fashn-ai/fashn-human-parser", "(huggingface cache)", "cache")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument(
        "--with-parser",
        action="store_true",
        help="also fetch the NVIDIA-licensed human parser weights (not needed here)",
    )
    args = parser.parse_args()
    target = Path(args.weights_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    try:
        download_tryon_model(target)
        download_dwpose(target)
        if args.with_parser:
            download_human_parser()
        else:
            print("Skipping the human parser: this project uses its own segmenter instead.")
    except ImportError as exc:
        print(
            f"missing dependency: {exc}. Install with: pip install -e '.[fashn]'", file=sys.stderr
        )
        return 2
    print("\nDownloaded:")
    for item in TRACKED:
        print(f"  {item['repo']}:{item['file']} -> {item['path']}")
    print("\nInference is now offline: no further network access is needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
