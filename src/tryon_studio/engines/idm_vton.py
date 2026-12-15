"""IDM-VTON engine: a generative try-on model called over Hugging Face.

IDM-VTON (KAIST) runs as a public Gradio Space on ZeroGPU. This engine does not
ship the weights; it calls the Space and returns the image it produces, so the
CPU deployment is a network call to a research model rather than a local
pipeline pretending to be one.

Boundary, measured and not a bug: the model is upper-body only. A flat-lay pair
of trousers comes back as a jacket on the chest and a dress comes back as its
top half, so this engine refuses those categories instead of returning a wrong
garment and calling it a result.

Space:   https://huggingface.co/spaces/yisol/IDM-VTON
Licence: non-commercial (research). Not for commercial use.
"""

from __future__ import annotations

import os
import tempfile
import time

from ..contracts import Category, TryOnRequest, TryOnResult
from .base import EngineBusy, EngineFailed

# The Space's own words for "the shared GPU is not available to us right now".
# A quota, a queue, a paused or unreachable Space: none of these is the caller's
# photo, and none of them should be reported as a failed try-on.
_BUSY_MARKERS = (
    "quota",
    "runs limit",
    "no gpu was available",
    "queue",
    "busy",
    "retry later",
    "invalid state",
    "paused",
    "temporarily",
    "aborted",
    "connection",
    "timeout",
    "timed out",
    "502",
    "503",
    "504",
)


def _is_busy_detail(detail: str) -> bool:
    """True when the Space is unavailable rather than unable to do this pair."""
    low = detail.lower()
    return any(marker in low for marker in _BUSY_MARKERS)


DEFAULT_SPACE = os.environ.get("TRYON_IDM_SPACE", "yisol/IDM-VTON")
DESCRIPTIONS = {
    Category.TOPS: "a garment",
}


class IdmVtonEngine:
    name = "idm-vton"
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
        if request.category is not Category.TOPS:
            raise EngineFailed(
                f"IDM-VTON is an upper-body model: it cannot dress a "
                f"{request.category.value} garment. Measured on 2026-12-09: trousers "
                "came back as a jacket on the chest and a slip dress came back as "
                "its top half. Use an upper-body garment here, or a lower-body "
                "model for bottoms and one-pieces."
            )
        from gradio_client import handle_file

        started = time.perf_counter()
        client = self._client_or_fail()
        description = str(request.meta.get("garment_description") or "a garment")
        with tempfile.TemporaryDirectory() as tmp:
            person_path = os.path.join(tmp, "person.png")
            garment_path = os.path.join(tmp, "garment.png")
            request.person.convert("RGB").save(person_path)
            request.garment.convert("RGB").save(garment_path)
            try:
                out = client.predict(
                    {"background": handle_file(person_path), "layers": [], "composite": None},
                    handle_file(garment_path),
                    description,
                    True,
                    False,
                    # ints, not floats: the Space's own handler raises a bare
                    # RuntimeError for a float here and returns no image. Found
                    # by A/B on the same pair on 2026-12-10.
                    int(request.steps),
                    int(request.seed),
                    api_name="/tryon",
                )
            except Exception as exc:  # noqa: BLE001 - surface the Space's own words
                # gradio_client wraps a Space-side failure in an exception whose
                # str() is often a bare class name, which told the caller nothing
                # on a real run. Carry the Space's own words through, and name
                # the quota and queue cases, which are the ones a user hits.
                detail = getattr(exc, "message", None) or str(exc) or repr(exc)
                if _is_busy_detail(detail):
                    raise EngineBusy(
                        "IDM-VTON space call failed: "
                        f"{detail} (the Space's free GPU quota, queue or state, not this app)"
                    ) from exc
                raise EngineFailed(f"IDM-VTON space call failed: {detail}") from exc
        image_path = out[0] if isinstance(out, (list, tuple)) else out
        if isinstance(image_path, dict):
            image_path = image_path.get("path") or image_path.get("url")
        if not image_path:
            raise EngineFailed("IDM-VTON returned no image")
        from PIL import Image

        images = [Image.open(image_path).convert("RGB").copy()]
        return TryOnResult(
            images=images,
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta={
                "space": self.space,
                "steps": request.steps,
                "seed": request.seed,
                "description": description,
                "token": "account" if self.token else "anonymous",
                "licence": "non-commercial (IDM-VTON research licence)",
                "note": "generative try-on called over the network; upper-body only",
            },
        )
