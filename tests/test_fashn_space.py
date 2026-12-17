"""The sellable engine path, pinned without a network call.

The point of these tests is not that gradio_client works - that is the Space's
job - but that this app sends the right arguments to it and reports the right
engine and licence back. A kiosk that silently falls back to a non-commercial
engine, or that reports FASHN while calling something else, is the failure this
file exists to catch.
"""

from __future__ import annotations

import sys
import types

import pytest
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import EngineBusy, EngineFailed
from tryon_studio.engines.fashn_space import FashnSpaceEngine


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


def _request(category=Category.TOPS, photo_type=GarmentPhotoType.FLAT_LAY) -> TryOnRequest:
    return TryOnRequest(
        person=Image.new("RGB", (64, 96), "white"),
        garment=Image.new("RGB", (48, 64), "navy"),
        category=category,
        garment_photo_type=photo_type,
        steps=30,
        seed=42,
    )


@pytest.fixture(autouse=True)
def stub_gradio_client(monkeypatch):
    """handle_file is imported inside run(); stub the module if it is absent."""
    if "gradio_client" not in sys.modules:
        module = types.ModuleType("gradio_client")
        module.handle_file = lambda path: {"path": path}
        monkeypatch.setitem(sys.modules, "gradio_client", module)
    else:  # pragma: no cover - only when the real package is installed
        monkeypatch.setattr("gradio_client.handle_file", lambda path: {"path": path}, raising=False)


def _engine_with(client: FakeClient) -> FashnSpaceEngine:
    engine = FashnSpaceEngine(space="fashn-ai/fashn-vton-1.5", token=None)
    engine._client = client
    return engine


def test_run_sends_the_space_the_request_it_was_given(tmp_path):
    out_path = tmp_path / "out.png"
    Image.new("RGB", (72, 96), "grey").save(out_path)
    client = FakeClient(result=str(out_path))

    result = _engine_with(client).run(_request())

    sent = client.calls[0]
    assert sent["category"] == "tops"
    assert sent["garment_photo_type"] == "flat-lay"
    assert sent["num_timesteps"] == 30
    assert isinstance(sent["num_timesteps"], int)
    assert sent["seed"] == 42
    assert sent["api_name"] == "/try_on"
    assert result.engine == "fashn-space"
    assert result.images[0].size == (72, 96)


def test_result_carries_the_engine_and_its_licence(tmp_path):
    out_path = tmp_path / "out.png"
    Image.new("RGB", (72, 96), "grey").save(out_path)

    result = _engine_with(FakeClient(result=str(out_path))).run(_request())

    assert result.meta["engine_label"] == "FASHN VTON v1.5"
    assert "Apache-2.0" in result.meta["licence"]
    assert "non-commercial" not in result.meta["licence"]
    assert result.meta["token"] == "anonymous"


def test_a_spent_quota_is_busy_not_a_failed_pair():
    error = RuntimeError("You have exceeded your ZeroGPU runs limit.")
    with pytest.raises(EngineBusy):
        _engine_with(FakeClient(error=error)).run(_request())


def test_any_other_space_error_is_a_failure_and_keeps_its_words():
    error = RuntimeError("invalid garment category for this model")
    with pytest.raises(EngineFailed) as raised:
        _engine_with(FakeClient(error=error)).run(_request())
    assert "invalid garment category" in str(raised.value)
    assert not isinstance(raised.value, EngineBusy)


def test_no_image_back_is_a_failure_not_an_empty_result():
    with pytest.raises(EngineFailed):
        _engine_with(FakeClient(result=None)).run(_request())


def test_it_does_not_refuse_a_one_piece_the_way_idm_does():
    """IDM-VTON refuses non-tops. This engine dresses all three slots, so a
    one-piece must reach the Space rather than being rejected here."""
    out_path = "/tmp/unused-one-piece.png"
    client = FakeClient(result=out_path)
    Image.new("RGB", (72, 96), "grey").save(out_path)

    result = _engine_with(client).run(_request(category=Category.ONE_PIECES))

    assert client.calls[0]["category"] == "one-pieces"
    assert result.engine == "fashn-space"
