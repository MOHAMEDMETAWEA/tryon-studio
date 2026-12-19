"""A busy shared GPU is not the visitor's bad photo.

Two failures reach the API from a generative engine and they must not look the
same to the person reading the page: the Space is out of quota or unreachable
(their photos were never processed) and the engine genuinely could not dress
this pair (their photo is the problem). The first shows a sample and says so;
the second keeps the message about the photos.
"""

from __future__ import annotations

import io
import sys
import types

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tryon_studio import api  # noqa: E402
from tryon_studio.api import app  # noqa: E402
from tryon_studio.contracts import Category, TryOnRequest  # noqa: E402
from tryon_studio.engines.base import EngineBusy, EngineFailed  # noqa: E402
from tryon_studio.engines.idm_vton import IdmVtonEngine, _is_busy_detail  # noqa: E402

client = TestClient(app)


class _SpaceError(Exception):
    """Stands in for gradio_client's AppError, which carries .message."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _StubClient:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def predict(self, *args, **kwargs):
        raise self._exc


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _request(person, garment) -> TryOnRequest:
    return TryOnRequest(
        person=person,
        garment=garment,
        category=Category.TOPS,
        consent=True,
    )


def _engine_raising(exc: Exception) -> IdmVtonEngine:
    engine = IdmVtonEngine()
    engine._client = _StubClient(exc)
    return engine


def _fake_gradio(monkeypatch) -> None:
    """gradio_client is not a dependency of this project, so CI has no copy.

    The engine imports handle_file inside run(); a stand-in keeps these tests
    exercising our own code path everywhere instead of skipping in CI, where the
    mapping matters most.
    """
    module = types.ModuleType("gradio_client")
    module.handle_file = lambda path: path  # noqa: E731 - a stand-in, not a helper
    monkeypatch.setitem(sys.modules, "gradio_client", module)


def test_a_spent_quota_raises_busy(person, garment, monkeypatch):
    _fake_gradio(monkeypatch)
    engine = _engine_raising(
        _SpaceError(
            "You have exceeded your ZeroGPU runs limit. Subscribe to Hugging Face PRO "
            "to get 40 min of ZeroGPU quota a day"
        )
    )
    with pytest.raises(EngineBusy):
        engine.run(_request(person, garment))


def test_a_paused_space_raises_busy(person, garment, monkeypatch):
    _fake_gradio(monkeypatch)
    engine = _engine_raising(
        _SpaceError("The current space is in the invalid state: PAUSED. Please contact the owner")
    )
    with pytest.raises(EngineBusy):
        engine.run(_request(person, garment))


def test_a_plain_engine_failure_stays_a_failure(person, garment, monkeypatch):
    _fake_gradio(monkeypatch)
    engine = _engine_raising(_SpaceError("could not dress this garment"))
    with pytest.raises(EngineFailed) as caught:
        engine.run(_request(person, garment))
    assert not isinstance(caught.value, EngineBusy)


def test_the_classifier_reads_the_spaces_words():
    assert _is_busy_detail("You have exceeded your ZeroGPU runs limit")
    assert _is_busy_detail("The current space is in the invalid state: PAUSED")
    assert _is_busy_detail("503 Service Unavailable")
    assert not _is_busy_detail("could not dress this garment")


def _post(monkeypatch, exc: Exception):
    class _Agent:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, request):
            raise exc

    monkeypatch.setattr(api, "TryOnAgent", _Agent)
    # These tests are about how a busy or failed engine is reported, not about
    # the gate, so the gate is opened for them on purpose.
    monkeypatch.setattr(api, "_DEMO_OPEN", True)
    return client.post(
        "/tryon",
        files={
            "person": ("person.png", _png_bytes(person_fixture()), "image/png"),
            "garment": ("garment.png", _png_bytes(garment_fixture()), "image/png"),
        },
        data={"category": "tops", "consent": "true", "engine": "idm-vton"},
    )


def person_fixture() -> Image.Image:
    image = Image.new("RGB", (256, 384), (232, 232, 236))
    return image


def garment_fixture() -> Image.Image:
    return Image.new("RGB", (200, 200), (255, 255, 255))


def test_a_busy_engine_answers_with_a_sample_and_the_truth(monkeypatch):
    response = _post(monkeypatch, EngineBusy("IDM-VTON space call failed: quota"))
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    assert report["fallback"] == "sample"
    assert report["fallback_reason"] == "engine_busy"
    assert response.json()["image_png_base64"]


def test_a_real_failure_still_blames_the_photos(monkeypatch):
    response = _post(monkeypatch, EngineFailed("garment_applied=fail"))
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "could not make this try-on from those two images" in detail


def test_every_busy_sample_the_code_names_exists():
    """The busy path is only real if the image is there.

    This was the live bug: the sample code was restored after a revert, the
    image was not, so every busy request fell through to the message that
    blames the visitor's photos.
    """
    from tryon_studio.api import _APP_DIR, _SAMPLE_BY_CATEGORY

    missing = [
        name for name in _SAMPLE_BY_CATEGORY.values() if not (_APP_DIR / "samples" / name).exists()
    ]
    assert not missing, f"busy samples named by the code but not in the repo: {missing}"
