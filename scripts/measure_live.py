"""Measure the live preview in a real browser, end to end.

Starts the API, opens /live in Chrome, feeds a real photograph as the camera frame
(and the fake device as the camera), runs the preview loop for a fixed number of
seconds, and reads the page's own frame counter. The number reported is the page's
number, not a re-derivation.

Usage:
    PYTHONPATH=src python3 scripts/measure_live.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PERSON = "/downloads/sweep/src/image_00008_00.jpg"
GARMENT = "/downloads/sweep/src/cloth_00035_00.jpg"


def main() -> int:
    server = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "tryon_studio.api:app",
            "--host", "127.0.0.1", "--port", "8011",
        ],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
    )
    try:
        deadline = time.time() + 40
        import urllib.request

        while time.time() < deadline:
            try:
                urllib.request.urlopen("http://127.0.0.1:8011/health", timeout=2)
                break
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="chrome",
                args=[
                    "--no-sandbox",
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                ],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 1400})
            page.goto("http://127.0.0.1:8011/live", wait_until="domcontentloaded")
            page.set_input_files("#garment", GARMENT)
            page.click("#prepare")
            page.wait_for_function(
                "document.getElementById('garment-note').textContent.includes('اتفصلت')",
                timeout=60000,
            )
            garment_note = page.inner_text("#garment-note")

            # Real photograph as the frame source: the fake camera is a moving pattern,
            # and a moving pattern is not what a visitor points at the product.
            page.set_input_files("#frame-file", PERSON)
            page.wait_for_timeout(12000)
            frames = page.inner_text("#frames")
            fps_photo = page.inner_text("#fps")
            page.screenshot(path="/downloads/sweep/live-preview.png", full_page=True)

            # Same loop with the camera device as the source.
            page.click("#start")
            page.wait_for_timeout(8000)
            fps_camera = page.inner_text("#fps")
            frames_camera = page.inner_text("#frames")
            page.screenshot(path="/downloads/sweep/live-camera.png", full_page=True)

            # The quality button, pressed on a host where the real engine is absent.
            page.click("#shoot")
            page.wait_for_timeout(2500)
            shoot_status = page.inner_text("#status")
            shoot_note = page.inner_text("#quality-note")
            page.screenshot(path="/downloads/sweep/live-shoot.png", full_page=True)
            result = {
                "shoot_status": shoot_status.replace("\n", " | "),
                "shoot_note": shoot_note,
                "garment": garment_note,
                "photo_frames": frames, "photo_fps": fps_photo,
                "camera_frames": frames_camera, "camera_fps": fps_camera,
            }
            print(json.dumps(result, ensure_ascii=False, indent=1))
            Path("/downloads/sweep/live-measure.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1)
            )
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
