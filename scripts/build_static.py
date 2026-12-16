"""Render the public page to plain files for a static host.

Why this exists: the free web service stops after fifteen minutes without traffic
and takes about fifty seconds to wake. A visitor who arrives while it is asleep
sees nothing at all, and a blank screen reads as a dead site. Served statically,
the page arrives at once and only the try-it box waits, showing the line it
already shows for a sleeping instance.

The HTML comes from `tryon_studio.api.render_index()`, the same function the live
service uses, so the gallery, the counts and the measured times cannot drift
between the static copy and the app. The page's own JavaScript posts to `/tryon`
and reads `/engines` as relative paths, so a static host that proxies those two
paths to the API needs no change to the page and no CORS header on the API.

Usage:
    python scripts/build_static.py            # writes _site/
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
OUT = ROOT / "_site"

# Directories the page references by absolute path (/gallery-real/..., /gallery/...).
ASSET_DIRS = ("gallery", "gallery-real", "samples")


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from tryon_studio.api import render_index  # imported here so --help stays cheap

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    html = render_index()
    if "<!--" in html:
        print("refusing to write a page with an unfilled placeholder", file=sys.stderr)
        return 1
    (OUT / "index.html").write_text(html, encoding="utf-8")

    copied = []
    for name in ASSET_DIRS:
        src = APP / name
        if src.is_dir():
            shutil.copytree(src, OUT / name)
            copied.append(f"{name}/ ({len(list(src.iterdir()))} files)")

    print(f"wrote {OUT / 'index.html'} ({len(html)} bytes)")
    for line in copied:
        print(f"copied {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
