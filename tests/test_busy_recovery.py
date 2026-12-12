import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tryon_studio import api
from tryon_studio.engines.base import EngineFailed


def _png(im):
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def _submit(client, person, garment, **form):
    return client.post(
        "/tryon",
        data={"consent": "true", **form},
        files={
            "person": ("person.png", _png(person), "image/png"),
            "garment": ("garment.png", _png(garment), "image/png"),
        },
    )


@pytest.mark.parametrize("engine", [None, "composite", "fashn"])
def test_busy_other_method_does_not_show_idm_sample(monkeypatch, person, garment, engine):
    def run(*_):
        raise EngineFailed("The render queue is busy. Please retry later.")

    monkeypatch.setattr(api.TryOnAgent, "run", run)
    with TestClient(api.app) as client:
        request = {} if engine is None else {"engine": engine}
        response = _submit(client, person, garment, **request)
    assert response.status_code == 400
    assert response.json() == {"detail": api.FAILED_MESSAGE}


def test_idm_queue_sample_then_real_cpu_retry(monkeypatch, person, garment):
    monkeypatch.setattr(
        api, "_busy_sample", lambda slot: garment if slot is api.Category.TOPS else None
    )
    original = api.TryOnAgent.run

    def run(self, request):
        if self.engine_name in (" IDM-VTON ", "idm-vton"):
            raise EngineFailed(
                "IDM-VTON space call failed: You have exceeded your ZeroGPU runs limit."
            )
        return original(self, request)

    monkeypatch.setattr(api.TryOnAgent, "run", run)
    with TestClient(api.app) as client:
        busy = _submit(client, person, garment, engine=" IDM-VTON ")
        assert busy.status_code == 200
        body = busy.json()
        assert body["report"]["fallback"] == "sample"
        assert body["report"]["engine"] == "idm-vton"
        assert body["report"]["attempts"] == 0
        assert Image.open(io.BytesIO(base64.b64decode(body["image_png_base64"]))).format == "PNG"
        unsupported = _submit(client, person, garment, engine="idm-vton", category="bottoms")
        assert unsupported.status_code == 400
        assert "image_png_base64" not in unsupported.json()
        retry = _submit(client, person, garment, engine="composite")
        assert retry.status_code == 200, retry.text
        body = retry.json()
        assert body["report"]["engine"] == "composite"
        assert "fallback" not in body["report"]
        assert (
            Image.open(io.BytesIO(base64.b64decode(body["image_png_base64"]))).size == person.size
        )


def test_idm_failed_and_sample_missing_return_errors(monkeypatch, person, garment):
    def run(*_):
        raise EngineFailed("IDM-VTON space call failed: queue is full, retry later")

    monkeypatch.setattr(api.TryOnAgent, "run", run)
    monkeypatch.setattr(api, "_busy_sample", lambda _slot: None)
    with TestClient(api.app) as client:
        response = _submit(client, person, garment, engine="idm-vton")
    assert response.status_code == 503
    assert response.json() == {
        "detail": {"code": "engine_busy", "message": "The shared try-on model is busy."}
    }


def test_idm_non_queue_failure_does_not_show_sample(monkeypatch, person, garment):
    def run(*_):
        raise EngineFailed("The engine returned no image.")

    monkeypatch.setattr(api.TryOnAgent, "run", run)
    with TestClient(api.app) as client:
        response = _submit(client, person, garment, engine="idm-vton")
    assert response.status_code == 400
    assert response.json() == {"detail": api.FAILED_MESSAGE}


def test_no_busy_sample_without_clearance_flag(monkeypatch):
    monkeypatch.delenv("TRYON_CLEARED_BUSY_SAMPLE", raising=False)
    assert api._busy_sample(api.Category.TOPS) is None
