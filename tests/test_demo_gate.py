"""What the service serves, and what stays closed.

Two paths live behind /tryon. The composite engine is our own code over BSD, MIT
and Apache libraries and loads no third-party model weights, so it is the path
that may be sold. The research engines (IDM-VTON, CC BY-NC-SA 4.0) may not be
sold, so they stay closed unless the operator opens them on purpose.

These tests exist so neither half can be quietly undone: opening the composite
path must not open the research one, and the page must keep saying both things.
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


def _post(client, **data):
    return client.post(
        "/tryon",
        files={"person": ("p.png", _png(), "image/png"), "garment": ("g.png", _png(), "image/png")},
        data={"category": "tops", "garment_type": "flat-lay", "consent": "true", **data},
    )


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "_DEMO_OPEN", False)
    return TestClient(api.app)


def test_the_research_engine_stays_closed_by_default(client):
    response = _post(client, engine="idm-vton")
    assert response.status_code == 403
    detail = response.json()["detail"]
    assert "closed" in detail
    assert "research-licensed" in detail


def test_the_composite_engine_is_closed_too_while_the_fix_is_unverified(client):
    # Closed on 19 Dec until a live render on the deployed box shows the shoes.
    # The composite path is the sellable one, so its gate is a separate line and
    # reopening it must be a deliberate edit, not a side effect.
    response = _post(client)
    assert response.status_code == 403
    assert "closed" in response.json()["detail"]


def test_the_page_says_what_you_get_and_what_stays_closed(client):
    body = client.get("/").text
    assert "no third-party model weights" in body
    assert "research-licensed render stays closed" in body
    assert "closed while a placement fix is verified" in body
    assert "demo artefacts" in body
    assert "not a finished one" in body
    assert "not what you get" in body


def test_opening_the_research_gate_is_one_flag_and_keeps_the_notice(monkeypatch):
    monkeypatch.setattr(api, "_DEMO_OPEN", True)
    client = TestClient(api.app)
    assert "no third-party model weights" in client.get("/").text
