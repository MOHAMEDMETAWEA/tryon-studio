"""Synthetic fixtures: no photos of real people in the test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SKIN = (214, 172, 140)
SHIRT = (40, 70, 150)
TROUSERS = (60, 60, 66)


def _person(width: int = 512, height: int = 768) -> Image.Image:
    img = Image.new("RGB", (width, height), (232, 232, 236))
    d = ImageDraw.Draw(img)
    cx = width // 2
    d.ellipse((cx - 46, 70, cx + 46, 170), fill=SKIN)  # head
    d.rectangle((cx - 18, 168, cx + 18, 200), fill=SKIN)  # neck
    d.polygon(  # torso
        [(cx - 92, 205), (cx + 92, 205), (cx + 80, 430), (cx - 80, 430)], fill=SHIRT
    )
    d.rectangle((cx - 120, 210, cx - 96, 400), fill=SKIN)  # arms
    d.rectangle((cx + 96, 210, cx + 120, 400), fill=SKIN)
    d.polygon(  # legs
        [(cx - 78, 430), (cx - 8, 430), (cx - 20, 700), (cx - 80, 700)], fill=TROUSERS
    )
    d.polygon([(cx + 8, 430), (cx + 78, 430), (cx + 80, 700), (cx + 20, 700)], fill=TROUSERS)
    return img


def _tshirt(width: int = 320, height: int = 340) -> Image.Image:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.polygon(
        [(90, 40), (230, 40), (300, 110), (250, 140), (250, 300), (70, 300), (70, 140), (20, 110)],
        fill=(200, 30, 40),
    )
    return img


@pytest.fixture
def person() -> Image.Image:
    return _person()


@pytest.fixture
def garment() -> Image.Image:
    return _tshirt()


@pytest.fixture
def person_path(tmp_path, person) -> Path:
    path = tmp_path / "person.png"
    person.save(path)
    return path


@pytest.fixture
def garment_path(tmp_path, garment) -> Path:
    path = tmp_path / "garment.png"
    garment.save(path)
    return path


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    """The per-IP limiter is process state, and the API tests post more than the
    window allows. `tests/test_api_security.py` sets its own limit and clears it."""
    from tryon_studio import api

    monkeypatch.setattr(api, "TRYON_LIMIT", 0, raising=False)
    monkeypatch.setattr(api, "PREVIEW_LIMIT", 0, raising=False)
    api._WINDOW_HITS.clear()


@pytest.fixture(autouse=True)
def _open_the_demo_gate(monkeypatch):
    """Exercise the engine paths with the demo gate open.

    The gate itself has its own tests in test_demo_gate.py, which set the flag
    back to closed; everything else here is about what the engine does once a
    request is allowed through.
    """
    from tryon_studio import api

    monkeypatch.setattr(api, "_DEMO_OPEN", True)
