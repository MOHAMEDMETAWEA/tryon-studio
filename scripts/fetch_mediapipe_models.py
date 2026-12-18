"""Download the MediaPipe task assets the licence-clean parser needs.

Run once per install, and in the build for any host that runs the quality
engine: ``python scripts/fetch_mediapipe_models.py``.

Both models are Apache-2.0 (see docs/licences.md for the source of that claim).
They are fetched rather than committed: 249 KB for the segmenter and 5.7 MB for
the pose landmarker.
"""

from __future__ import annotations

import sys

from tryon_studio.engines.seg_parser import ensure_models


def main() -> int:
    paths = ensure_models()
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
