"""The three things a stranger must not be able to do to the live service.

Added after a security sweep on 12 December 2026 found the API docs open, the
render path unlimited, and error messages naming internals. Each test below is
one of those findings, written so it fails if the guard is removed.
"""

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("TRYON_DOCS", "0")


@pytest.fixture()
def client():
    from tryon_studio import api

    api._WINDOW_HITS.clear()
    return TestClient(api.app)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _pair(person, garment):
    return {
        "person": ("p.png", _png(person), "image/png"),
        "garment": ("g.png", _png(garment), "image/png"),
    }


def _form():
    return {
        "category": "tops",
        "garment_type": "flat-lay",
        "engine": "composite",
        "consent": "true",
    }


def test_docs_and_openapi_are_not_public(client):
    """An endpoint map is free reconnaissance. Both are off unless TRYON_DOCS=1."""
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_the_render_path_is_rate_limited_per_ip(client, person, garment, monkeypatch):
    """A handful of uploads is enough to take one free instance down."""
    from tryon_studio import api

    monkeypatch.setattr(api, "TRYON_LIMIT", 2)
    monkeypatch.setattr(api, "TRYON_WINDOW_S", 600.0)
    api._WINDOW_HITS.clear()
    headers = {"x-forwarded-for": "203.0.113.7"}
    codes = [
        client.post(
            "/tryon", files=_pair(person, garment), data=_form(), headers=headers
        ).status_code
        for _ in range(3)
    ]
    assert codes[:2] == [200, 200], codes
    assert codes[2] == 429, codes
    refused = client.post("/tryon", files=_pair(person, garment), data=_form(), headers=headers)
    assert refused.status_code == 429
    assert "capacity" in refused.json()["detail"]
    assert refused.headers.get("retry-after")


def test_a_failure_tells_the_caller_nothing_about_the_inside(client, person, monkeypatch, caplog):
    """The same message to everyone; the engine's own words stay in the log."""
    from tryon_studio import api

    monkeypatch.setattr(api, "TRYON_LIMIT", 50)
    api._WINDOW_HITS.clear()
    flat = Image.new("RGB", (600, 600), (250, 250, 250))
    response = client.post(
        "/tryon",
        files=_pair(person, flat),
        data=_form(),
        headers={"x-forwarded-for": "198.51.100.9"},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail == api.FAILED_MESSAGE
    assert "cut-out" not in detail and "coverage" not in detail and "fashn" not in detail
    assert any("could not be separated" in record.getMessage() for record in caplog.records)


def test_second_simultaneous_render_is_refused(client, monkeypatch):
    """One core, one render. A composite render measured 42.9 s of engine time,
    so a second simultaneous render is refused at once rather than queueing."""
    import threading

    from tryon_studio import api

    monkeypatch.setattr(api, "_RENDER_SLOTS", threading.BoundedSemaphore(0))
    person = Image.new("RGB", (512, 768), (200, 190, 180))
    garment = Image.new("RGB", (512, 512), (20, 40, 120))
    response = client.post("/tryon", data=_form(), files=_pair(person, garment))
    assert response.status_code == 429
    assert response.headers.get("retry-after") == "30"
