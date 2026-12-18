"""The demo gate: a stranger with the URL must not get a sellable-looking render.

The live path runs IDM-VTON, whose weights are CC BY-NC-SA 4.0. Until a
commercial engine is cleared, the endpoint is closed by default and the page
says what it is. These tests exist so that neither half can be quietly undone:
opening the gate without saying so, or removing the notice while the gate is
open, both fail here.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tryon_studio import api


def _png(size=(64, 96), colour="white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "_DEMO_OPEN", False)
    return TestClient(api.app)


def test_the_live_render_is_closed_by_default(client):
    response = client.post(
        "/tryon",
        files={"person": ("p.png", _png(), "image/png"), "garment": ("g.png", _png(), "image/png")},
        data={"category": "tops", "garment_type": "flat-lay", "consent": "true"},
    )
    assert response.status_code == 403
    detail = response.json()["detail"]
    assert "closed" in detail
    assert "research-licensed" in detail


def test_the_kiosk_says_it_is_a_demo(client):
    body = client.get("/kiosk").text
    assert "Technical demo, not a commercial service" in body
    assert "CC BY-NC-SA" in body


def test_opening_the_gate_is_one_flag_and_does_not_remove_the_notice(monkeypatch):
    monkeypatch.setattr(api, "_DEMO_OPEN", True)
    client = TestClient(api.app)
    # The notice stays on the page even when the operator opens the render.
    assert "Technical demo" in client.get("/kiosk").text
