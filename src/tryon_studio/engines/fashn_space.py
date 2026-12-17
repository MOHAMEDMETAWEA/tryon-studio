"""FASHN VTON v1.5, called over the official public Space.

Why this file exists: the sellable engine is FASHN VTON v1.5, whose weights are
Apache-2.0, and the deployment has neither a GPU nor the weights. The official
FASHN Space runs those same weights on a shared ZeroGPU, so the kiosk can call
the engine we are allowed to sell instead of IDM-VTON, whose weights are
CC BY-NC-SA and may not be used commercially.

This is the same pattern as idm_vton.py - the GPU lives on the Space, not on
this machine - with one difference that matters to a customer: the licence
travels in the result's meta, so every render says which engine made it and
what that engine's terms are.
"""

from __future__ import annotations

import os
import tempfile
import time

from ..contracts import TryOnRequest, TryOnResult
from .base import EngineBusy, EngineFailed

DEFAULT_SPACE = os.environ.get("TRYON_FASHN_SPACE", "fashn-ai/fashn-vton-1.5")

# The Space's own words for "the shared GPU is not available to us right now".
_BUSY_MARKERS = (
    "exceeded your zerogpu runs limit",
    "gpu quota",
    "no gpu was available",
    "quota",
    "queue is full",
    "too many requests",
    "is currently busy",
    "try again later",
)

_LABEL = "FASHN VTON v1.5"
_LICENCE = "Apache-2.0 (weights), commercial use permitted"


def _is_busy_detail(detail: str) -> bool:
    """True when the Space is unavailable rather than unable to do this pair."""
    low = detail.lower()
    return any(marker in low for marker in _BUSY_MARKERS)


class FashnSpaceEngine:
    name = "fashn-space"
    # The GPU lives on the Space, not on this machine.
    requires_gpu = False

    def __init__(
        self,
        space: str | None = None,
        token: str | None = None,
        timeout_s: float = 300.0,
    ):
        self.space = space or DEFAULT_SPACE
        self.token = token or os.environ.get("HF_TOKEN") or None
        self.timeout_s = timeout_s
        self._client = None

    def available(self) -> tuple[bool, str]:
        try:
            import gradio_client  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - probe must never raise
            return False, f"gradio_client is not installed: {exc}"
        return True, ""

    def _client_or_fail(self):
        if self._client is None:
            try:
                from gradio_client import Client
            except Exception as exc:  # noqa: BLE001
                raise EngineFailed(f"gradio_client is not installed: {exc}") from exc
            kwargs = {}
            if self.token:
                kwargs["hf_token"] = self.token
            self._client = Client(self.space, verbose=False, **kwargs)
        return self._client

    def run(self, request: TryOnRequest) -> TryOnResult:
        # Unlike IDM-VTON this engine dresses all three slots, so it does not
        # refuse a category. It does refuse to pretend: a one-piece that comes
        # back as a top is a failure the caller must see, and that judgement
        # lives in the evaluation, not here.
        from gradio_client import handle_file

        started = time.perf_counter()
        client = self._client_or_fail()
        with tempfile.TemporaryDirectory() as tmp:
            person_path = os.path.join(tmp, "person.png")
            garment_path = os.path.join(tmp, "garment.png")
            request.person.convert("RGB").save(person_path)
            request.garment.convert("RGB").save(garment_path)
            try:
                out = client.predict(
                    person_image=handle_file(person_path),
                    garment_image=handle_file(garment_path),
                    category=request.category.value,
                    garment_photo_type=request.garment_photo_type.value,
                    # ints, not floats: a float here is a bare handler error on
                    # the IDM Space, and the same class of bug is worth not
                    # repeating on this one.
                    num_timesteps=int(request.steps),
                    guidance_scale=float(request.guidance_scale),
                    seed=int(request.seed),
                    # No region mask on this path yet, so the engine keeps its
                    # own parser answer. When the mask is wired through, this
                    # becomes False and the mask travels with the request.
                    segmentation_free=True,
                    api_name="/try_on",
                )
            except Exception as exc:  # noqa: BLE001 - surface the Space's own words
                detail = getattr(exc, "message", None) or str(exc) or repr(exc)
                if _is_busy_detail(detail):
                    raise EngineBusy(
                        "FASHN space call failed: "
                        f"{detail} (the Space's free GPU quota, queue or state, not this app)"
                    ) from exc
                raise EngineFailed(f"FASHN space call failed: {detail}") from exc

        image_path = out[0] if isinstance(out, (list, tuple)) else out
        if isinstance(image_path, dict):
            image_path = image_path.get("path") or image_path.get("url")
        if not image_path:
            raise EngineFailed("FASHN space returned no image")

        from PIL import Image

        images = [Image.open(image_path).convert("RGB").copy()]
        return TryOnResult(
            images=images,
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta={
                "space": self.space,
                "engine_label": _LABEL,
                "steps": request.steps,
                "seed": request.seed,
                "guidance_scale": request.guidance_scale,
                "token": "account" if self.token else "anonymous",
                "licence": _LICENCE,
                "note": "generative try-on called over the network; all three garment slots",
            },
        )
