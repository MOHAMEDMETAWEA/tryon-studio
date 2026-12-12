"""Fail if an engine the page offers is not actually runnable here.

Written after 12 December 2026: a deploy rebuilt the demo environment from
requirements-demo.txt, which never declared gradio_client, and the IDM-VTON
engine - the page's default - went unavailable on a deploy that Render reported
as Live. /health said so; nobody read it.

Usage:
    python scripts/health_gate.py --url http://127.0.0.1:8123
    python scripts/health_gate.py --url https://tryon-studio-q9g3.onrender.com

Exit code 0 only when every required engine reports available. A non-zero exit
prints the server's own reason for each engine that is not.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

# The page offers these by default. An engine here must be runnable, or the page
# is offering a click that cannot work.
REQUIRED = ("composite", "idm-vton")


def fetch(url: str, timeout: float = 30.0) -> dict:
    base = url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError(f"not an http(s) URL: {url}")
    # The URL is operator-supplied and scheme-checked just above; the audit rule
    # is about untrusted input reaching urlopen, which this is not.
    with urllib.request.urlopen(f"{base}/health", timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--require", nargs="*", default=list(REQUIRED))
    args = parser.parse_args()

    try:
        body = fetch(args.url, args.timeout)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"::error::/health unreachable at {args.url}: {exc}")
        return 1

    engines = body.get("engines") or {}
    bad = []
    for name in args.require:
        info = engines.get(name)
        if info is None:
            bad.append(f"{name}: missing from /health")
        elif not info.get("available"):
            bad.append(f"{name}: {info.get('reason') or 'unavailable, no reason given'}")
        else:
            print(f"ok  {name}: available")

    for name, info in engines.items():
        if name not in args.require:
            state = "available" if info.get("available") else "unavailable"
            print(f"--  {name}: {state} ({info.get('reason') or 'no reason'})")

    if bad:
        for line in bad:
            print(f"::error::engine not runnable: {line}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
