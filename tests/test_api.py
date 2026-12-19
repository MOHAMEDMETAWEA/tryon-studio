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


def test_public_status_keeps_engine_details_private(monkeypatch):
    from tryon_studio import api

    monkeypatch.setattr(
        api,
        "available_engines",
        lambda: {
            "composite": {"available": True, "reason": "internal details"},
            "idm-vton": {"available": True, "reason": ""},
            "fashn": {"available": False, "reason": "private diagnostic"},
        },
    )
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["ok"] is True
    # /health names the build it is running - commit, branch, start time and
    # whether the real-render path is on - because a claim about "the live
    # build" should rest on a fact rather than on behaviour. What must not leak
    # is the engine probe and its reasons, and never the Pillow version.
    assert set(body) == {
        "ok",
        "pillow_patched",
        "commit",
        "branch",
        "started_at",
        "real_render",
        # Resident memory, added 19 Dec to measure whether the pose model fits on
        # the 512 MB demo box. A number about this process, not a diagnostic.
        "memory_kb",
    }
    assert isinstance(body["pillow_patched"], bool)
    assert "internal details" not in str(body)
    assert "private diagnostic" not in str(body)
    engines = client.get("/engines")
    assert engines.status_code == 200
    assert engines.json() == {"engines": ["composite", "idm-vton"]}


def test_health_reports_whether_pillow_is_patched(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from tryon_studio import api

    def at(version: str) -> bool:
        monkeypatch.setattr(api, "_dist_version", lambda name: version)
        return client.get("/health").json()["pillow_patched"]

    assert at("13.0.0") is True
    assert at("14.2.1") is True
    assert at("12.3.0") is False
    assert at("13.0.0rc1") is False
    assert at("13.0") is False

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(api, "_dist_version", missing)
    assert client.get("/health").json()["pillow_patched"] is False


def test_engine_probe_failure_returns_a_generic_status(monkeypatch):
    from tryon_studio import api

    def unavailable():
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr(api, "available_engines", unavailable)
    assert client.get("/health").json()["ok"] is True
    response = client.get("/engines")
    assert response.status_code == 503
    assert response.json() == {"detail": "Try-on methods are unavailable."}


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


def test_tryon_accepts_a_flat_lay_product_shot(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={
            "category": "tops",
            "garment_type": "flat-lay",
            "consent": "true",
            "engine": "composite",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["report"]["images"] == 1


def test_unknown_garment_type_is_a_400_not_a_crash(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "tops", "garment_type": "hologram", "consent": "true"},
    )
    assert response.status_code == 400
    assert "garment photo type" in response.json()["detail"]


def test_unavailable_engine_is_a_400_with_the_reason(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "tops", "consent": "true", "engine": "no-such-engine"},
    )
    assert response.status_code == 400
    assert "no-such-engine" in response.json()["detail"]


def test_page_serves_the_demo_and_its_gallery():
    response = client.get("/")
    assert response.status_code == 200
    assert "/gallery-real/blazer.png" in response.text
    assert 'id="garment_type"' in response.text
    # The gallery the page shows is the engine's own output, served as files so a
    # visitor can open one full size. Every file the page references must exist,
    # or the page is advertising a render nobody can look at.
    for name in (
        "tee",
        "jeans",
        "formal-shirt",
        "sweatshirt",
        "checked-shirt",
        "heavyset-blazer",
        "blazer",
    ):
        assert client.get(f"/gallery-real/{name}.png").status_code == 200, name


def test_a_file_that_is_not_an_image_is_a_400(person):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.txt", b"not a png", "text/plain"),
            "garment": ("garment.png", _png_bytes(person), "image/png"),
        },
        data={"category": "tops", "consent": "true"},
    )
    assert response.status_code == 400
    assert "not a readable image" in response.json()["detail"]
    assert "person" in response.json()["detail"]


def test_unknown_category_is_a_400(person, garment):
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "hats", "consent": "true"},
    )
    assert response.status_code == 400
    assert "hats" in response.json()["detail"] or "category" in response.json()["detail"]


def test_a_huge_photo_is_shrunk_to_the_service_limit(garment):
    # a phone photo is easily wider than MAX_SIDE; the service shrinks it rather
    # than dying on a free instance's memory
    from tryon_studio.api import MAX_SIDE

    big = Image.new("RGB", (MAX_SIDE * 2, MAX_SIDE + 200), (120, 120, 125))
    response = client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(big), "image/png"),
            "garment": ("garment.png", _png_bytes(garment), "image/png"),
        },
        data={"category": "tops", "consent": "true", "engine": "composite"},
    )
    assert response.status_code == 200, response.text
    out = Image.open(io.BytesIO(base64.b64decode(response.json()["image_png_base64"])))
    assert max(out.size) <= MAX_SIDE


def test_the_served_page_tells_the_visitor_what_the_wait_is():
    # a 40-60 second render with no feedback reads as a broken page: pin the
    # progress line, the honest wait copy and the consent message
    page = client.get("/").text
    assert 'id="progress"' in page
    assert "Waking the free instance" in page
    assert "30-60 seconds" in page
    assert "Tick the consent box" in page


def test_the_served_page_carries_the_composite_label():
    # the page tells the visitor the result says it is a composite: pin the notice
    # and the download name so the promise cannot silently stop being true
    page = client.get("/").text
    assert 'id="result-label"' in page
    assert "not a generated photograph" in page
    assert "composite-baseline.png" in page
