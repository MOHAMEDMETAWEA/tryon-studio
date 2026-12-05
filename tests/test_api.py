"""The HTTP surface, exercised end to end with the CPU engine."""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tryon_studio.api import app  # noqa: E402

client = TestClient(app)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_lists_both_engines():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert set(body["engines"]) == {"composite", "fashn"}


def test_tryon_returns_an_image_and_a_report(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "tops", "consent": "true", "engine": "composite"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["report"]["engine"] == "composite"
    assert body["report"]["images"] == 1
    decoded = Image.open(io.BytesIO(base64.b64decode(body["image_png_base64"])))
    assert decoded.size == person.size


def test_tryon_without_consent_is_a_400(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "tops", "consent": "false"},
    )
    assert response.status_code == 400
    assert "Consent" in response.json()["detail"]
