"""Publish the contents of ``space/`` to a Hugging Face Space.

Nothing happens without both an ``HF_TOKEN`` in the environment and ``--yes`` on
the command line, because publishing is the one step that puts this in front of
other people. It creates the Space if it does not exist, uploads ``space/``, and
stops. It does not render anything, so it cannot tell you the Space works: after
it finishes, open the Space, render one image, and write the time into
``docs/space-deploy.md``.

    HF_TOKEN=hf_... python scripts/deploy_space.py --space <user>/tryon-studio --yes

ZeroGPU hardware is not requested here. A ZeroGPU Space needs an account that is
eligible for it (PRO, or an account older than 30 days), and asking for hardware
the account cannot have fails with a message that is easier to read in the web UI.
Set it in the Space's Settings once the Space exists.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parent.parent / "space"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True, help="repo id, e.g. user/tryon-studio")
    parser.add_argument("--folder", default=str(SPACE_DIR), help="folder to upload")
    parser.add_argument("--yes", action="store_true", help="actually publish")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not (folder / "app.py").is_file():
        print(f"no app.py in {folder}", file=sys.stderr)
        return 2
    if not args.yes:
        print(f"dry run: would upload {folder} to space {args.space}; pass --yes to publish")
        return 0
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set", file=sys.stderr)
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    url = api.create_repo(
        repo_id=args.space, repo_type="space", space_sdk="gradio", exist_ok=True
    )
    api.upload_folder(folder_path=str(folder), repo_id=args.space, repo_type="space")
    print(f"uploaded {folder} to {url}")
    print("next: set hardware to ZeroGPU in the Space settings, then render one image and time it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
