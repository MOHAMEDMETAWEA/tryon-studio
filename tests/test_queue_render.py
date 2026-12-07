"""The real-render queue must never say 'done' without an image, and must say why it failed."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tryon_studio import api  # noqa: E402
from tryon_studio.queue_render import (  # noqa: E402
    MESSAGES,
    BackendUnavailable,
    QuotaExhausted,
    RenderQueue,
    quota_retry_text,
)


class Fake:
    def __init__(self, outcome: object, tmp: Path) -> None:
        self.outcome, self.tmp = outcome, tmp

    def render(self, person, garment, category, photo_type):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        out = self.tmp / "out.png"
        Image.new("RGB", (8, 8), "white").save(out)
        return out


def _wait(job, state_not="queued", limit=3.0):
    t0 = time.time()
    while job.state in {"queued", "rendering"} and time.time() - t0 < limit:
        time.sleep(0.02)
    return job


def _q(outcome, tmp_path):
    return RenderQueue(Fake(outcome, tmp_path), tmp_path)


def test_done_only_with_an_image(tmp_path):
    job = _wait(_q(None, tmp_path).submit(tmp_path, tmp_path, "tops", "flat-lay"))
    assert job.state == "done" and job.result is not None and job.view()["has_image"]


def test_quota_says_when_to_come_back(tmp_path):
    err = QuotaExhausted("exceeded your free ZeroGPU quota. Try again in 6:08:59.")
    job = _wait(_q(err, tmp_path).submit(tmp_path, tmp_path, "tops", "flat-lay"))
    view = job.view()
    assert job.state == "quota" and not view["has_image"]
    assert "6 hours 8 minutes" in view["message"] and "Nothing was rendered" in view["message"]


def test_unknown_quota_text_admits_it():
    assert "unknown" in quota_retry_text("quota gone")


def test_unavailable_and_failed_are_not_done(tmp_path):
    for exc, state in (
        (BackendUnavailable("down"), "unavailable"),
        (RuntimeError("boom"), "failed"),
    ):
        job = _wait(_q(exc, tmp_path).submit(tmp_path, tmp_path, "tops", "flat-lay"))
        assert job.state == state and not job.view()["has_image"]


def test_switched_off_is_said(tmp_path):
    job = RenderQueue(None, tmp_path).submit(tmp_path, tmp_path, "tops", "flat-lay")
    assert job.state == "off" and "switched off" in job.view()["message"]


def test_no_message_claims_success_except_done():
    for state, text in MESSAGES.items():
        if state != "done":
            assert "Done" not in text and "made by the real engine" not in text


def _png():
    b = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(b, format="PNG")
    return b.getvalue()


def test_endpoint_needs_both_ticks_and_reports_off_by_default():
    c = TestClient(api.app)
    files = {"person": ("p.png", _png(), "image/png"), "garment": ("g.png", _png(), "image/png")}
    assert c.post("/render-request", files=files, data={"consent": "true"}).status_code == 400
    ok = c.post("/render-request", files=files, data={"consent": "true", "adult": "true"})
    assert ok.status_code == 200 and ok.json()["state"] == "off"
    assert c.get("/render-status/nope").status_code == 404
