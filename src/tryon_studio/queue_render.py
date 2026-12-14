"""A real-render request that tells the truth about waiting.

The quality engine cannot run on the free web host. A visitor can ask for one real
render; it goes to FASHN's public Space on a shared free GPU, one job at a time.
That can be slow, or be refused when the day's free quota is gone, and the page
must say so in plain words. Every state below has the sentence a visitor sees.
Nothing here pretends a render happened that did not.

The backend is injectable so tests never touch the network.
"""

from __future__ import annotations

import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# What a visitor reads for each state. No state says "done" unless an image exists.
MESSAGES: dict[str, str] = {
    "queued": "Waiting for the free GPU. This can take a few minutes, and other people's jobs go first.",  # noqa: E501
    "rendering": "Rendering on a shared free GPU. A render takes 10 to 30 seconds once it starts.",
    "done": "Done. This image was made by the real engine, not the composite preview.",
    "quota": "The free GPU's daily allowance is used up. Nothing was rendered. {retry}",
    "unavailable": "The real engine is not reachable right now, so nothing was rendered. The composite preview still works.",  # noqa: E501
    "failed": "The render failed and no image was made. Nothing was charged, because nothing here costs money.",  # noqa: E501
    "off": "Real renders are switched off on this site. The composite preview still works.",
}

_QUOTA = re.compile(r"Try again in\s+(\d+):(\d{2}):(\d{2})")


def quota_retry_text(error: str) -> str:
    """Turn the Space's own 'Try again in H:MM:SS' into words, or say we do not know."""
    m = _QUOTA.search(error)
    if not m:
        return "The next free render window is unknown."
    h, mi, _ = (int(x) for x in m.groups())
    parts = []
    if h:
        parts.append(f"{h} hour{'s' if h != 1 else ''}")
    if mi or not h:
        parts.append(f"{mi} minute{'s' if mi != 1 else ''}")
    return "The Space says to try again in about " + " ".join(parts) + "."


class RenderBackend(Protocol):
    def render(self, person: Path, garment: Path, category: str, photo_type: str) -> Path: ...


class QuotaExhausted(Exception):
    pass


class BackendUnavailable(Exception):
    pass


# Masking is a property of the category, not a choice for a caller to remember.
# Maskless inference hands the model the person photo untouched, so a one-piece is
# painted over whatever the person is already wearing: on our person image the jeans
# survive under the dress at 8 steps and at 30. Masked inference re-renders the lower
# body and they go. docs/fashn-category-settings.md carries the cells.
# `bottoms` stays maskless until the masked trousers cell has been run.
MASKED_CATEGORIES = frozenset({"one-pieces"})


def segmentation_free_for(category: str) -> bool:
    """Whether the engine may skip the clothing-agnostic mask for this category."""
    return category.strip().lower() not in MASKED_CATEGORIES


class SpaceBackend:
    """FASHN's official Space, through gradio_client. Settings follow the category."""

    SPACE = "fashn-ai/fashn-vton-1.5"

    def __init__(self, token: str | None = None) -> None:
        self.token = token or os.environ.get("HF_TOKEN")

    def render(self, person: Path, garment: Path, category: str, photo_type: str) -> Path:
        try:
            from gradio_client import Client, handle_file
        except ImportError as exc:
            raise BackendUnavailable("gradio_client is not installed") from exc
        try:
            client = Client(self.SPACE, token=self.token, verbose=False)
            out = client.predict(
                person_image=handle_file(str(person)),
                garment_image=handle_file(str(garment)),
                category=category,
                garment_photo_type=photo_type,
                num_timesteps=30,
                guidance_scale=1.5,
                seed=42,
                segmentation_free=segmentation_free_for(category),
                api_name="/try_on",
            )
        except Exception as exc:  # noqa: BLE001 - classify by the Space's own message
            text = str(exc)
            if "quota" in text.lower():
                raise QuotaExhausted(text) from exc
            raise BackendUnavailable(text) from exc
        return Path(out if isinstance(out, str) else out["path"])


@dataclass
class Job:
    id: str
    state: str = "queued"
    detail: str = ""
    result: Path | None = None
    started: float = field(default_factory=time.time)
    seconds: float | None = None

    def view(self) -> dict:
        msg = MESSAGES[self.state]
        if self.state == "quota":
            msg = msg.format(retry=quota_retry_text(self.detail))
        return {
            "id": self.id,
            "state": self.state,
            "message": msg,
            "seconds": self.seconds,
            "has_image": self.result is not None,
        }


class RenderQueue:
    """One worker, a small bounded queue. When it is full, say so instead of piling up."""

    MAX_WAITING = 3

    def __init__(self, backend: RenderBackend | None, workdir: Path) -> None:
        self.backend = backend
        self.workdir = workdir
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._active = 0

    def submit(self, person: Path, garment: Path, category: str, photo_type: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12])
        if self.backend is None:
            job.state = "off"
            self.jobs[job.id] = job
            return job
        with self._lock:
            if self._active >= self.MAX_WAITING:
                job.state = "unavailable"
                job.detail = "queue full"
                self.jobs[job.id] = job
                return job
            self._active += 1
        self.jobs[job.id] = job
        threading.Thread(
            target=self._run, args=(job, person, garment, category, photo_type), daemon=True
        ).start()
        return job

    def _run(self, job: Job, person: Path, garment: Path, category: str, photo_type: str) -> None:
        try:
            with _SINGLE:  # one real render at a time
                job.state = "rendering"
                t0 = time.perf_counter()
                job.result = self.backend.render(person, garment, category, photo_type)  # type: ignore[union-attr]
                job.seconds = round(time.perf_counter() - t0, 1)
                job.state = "done"
        except QuotaExhausted as exc:
            job.state, job.detail = "quota", str(exc)
        except BackendUnavailable as exc:
            job.state, job.detail = "unavailable", str(exc)
        except Exception as exc:  # noqa: BLE001
            job.state, job.detail = "failed", str(exc)
        finally:
            with self._lock:
                self._active -= 1


_SINGLE = threading.Lock()
