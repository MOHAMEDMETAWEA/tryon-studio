"""Minimal HTTP service.

Run with:  uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000

The API is deliberately boring: one endpoint that takes two files and a form,
returns one PNG plus the agent report.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import EngineBusy, EngineFailed, EngineUnavailable, available_engines
from .queue_render import RenderQueue, SpaceBackend
from .safety import SafetyError

logger = logging.getLogger("tryon_studio.api")


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Dependency diagnostics belong in operator logs, not public responses.
    try:
        for name, info in available_engines().items():
            if not info["available"]:
                logger.warning("engine %s unavailable: %s", name, info["reason"])
    except Exception:  # noqa: BLE001 - keep liveness independent of optional engines
        logger.exception("could not inspect engine availability at startup")
    yield


# The API docs are closed on the deployed service: nothing on the public page
# links to them, and an endpoint map is free reconnaissance. Set TRYON_DOCS=1 to
# get /docs and /openapi.json back for local work.
_DOCS = os.environ.get("TRYON_DOCS") == "1"
app = FastAPI(
    lifespan=_lifespan,
    title="tryon-studio",
    version="0.1.0",
    docs_url="/docs" if _DOCS else None,
    redoc_url="/redoc" if _DOCS else None,
    openapi_url="/openapi.json" if _DOCS else None,
)
_APP_DIR = Path(__file__).resolve().parents[2] / "app"
_INDEX = _APP_DIR / "index.html"
_KIOSK = _APP_DIR / "kiosk.html"
_KIOSK_CATALOG = _APP_DIR / "kiosk" / "catalog.json"


# ---------------------------------------------------------------------------
# Rate limits
#
# A real render is about 30 seconds of one free CPU core, so a handful of
# simultaneous uploads is enough to take the site down. Every expensive entry
# point counts against a per-IP window and fails closed with a message a visitor
# can act on, instead of queueing until the instance dies.
# ---------------------------------------------------------------------------

_WINDOW_HITS: dict[str, list[float]] = {}
_WINDOW_LOCK = threading.Lock()

TRYON_LIMIT = int(os.environ.get("TRYON_LIMIT", "6"))
TRYON_WINDOW_S = float(os.environ.get("TRYON_WINDOW_S", "600"))
PREVIEW_LIMIT = int(os.environ.get("PREVIEW_LIMIT", "600"))
PREVIEW_WINDOW_S = float(os.environ.get("PREVIEW_WINDOW_S", "60"))

CAPACITY_MESSAGE = (
    "This demo is at capacity right now. It runs on one free instance, so only a few "
    "renders can run at a time. Try again in a few minutes."
)
FAILED_MESSAGE = (
    "We could not make this try-on from those two images. Use a clear photo of one "
    "person and a photo of one garment on a plain background, then try again."
)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _retry_after(key: str, limit: int, window_s: float) -> float | None:
    """None when the caller may go ahead, otherwise seconds until it may."""
    now = time.monotonic()
    with _WINDOW_LOCK:
        hits = [t for t in _WINDOW_HITS.get(key, []) if now - t < window_s]
        if len(hits) >= limit:
            _WINDOW_HITS[key] = hits
            return max(1.0, window_s - (now - hits[0]))
        hits.append(now)
        _WINDOW_HITS[key] = hits
    return None


def _limit(request: Request, bucket: str, limit: int, window_s: float) -> None:
    if limit <= 0:  # 0 disables the limit: local work and the test suite set it
        return
    wait = _retry_after(f"{bucket}:{_client_ip(request)}", limit, window_s)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=CAPACITY_MESSAGE,
            headers={"Retry-After": str(int(wait))},
        )


app.mount("/gallery", StaticFiles(directory=_APP_DIR / "gallery"), name="gallery")
# The engine's own renders, served as files rather than embedded blobs, so a
# visitor can open one full size. Kept separate from /gallery so that nothing
# on the page can confuse a generated photograph with the CPU composite.
app.mount(
    "/gallery-real",
    StaticFiles(directory=_APP_DIR / "gallery-real"),
    name="gallery-real",
)


_GALLERY_INDEX = _APP_DIR / "gallery-real" / "index.json"

_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def _word(n: int) -> str:
    return _WORDS.get(n, str(n))


def gallery_rows() -> list[dict]:
    """The one source of truth for every render on the page.

    The gallery, the timing table and every count in the prose are built from
    this list, so a number in a sentence cannot drift from the table under it.
    """
    return json.loads(_GALLERY_INDEX.read_text())


def _figure(row: dict) -> str:
    return (
        f'    <figure><img src="{row["file"]}" alt="{row["alt"]}">'
        f"<figcaption>{row['caption']} &middot; {row['seconds']} s</figcaption></figure>"
    )


def _table_rows(rows: list[dict]) -> str:
    return "\n".join(
        f"      <tr><td>{r['label']}</td><td>{r['category']}</td>"
        f"<td>{r['input']}</td><td>{r['seconds']} s</td></tr>"
        for r in rows
    )


def _and_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def counts_sentence(rows: list[dict], others: list[dict]) -> str:
    garments = {r["garment"] for r in rows}
    bodies = {r["body"] for r in rows}
    inputs = {r["input"] for r in rows}
    present = {r["category"] for r in rows}
    cats = [c for c in ("tops", "bottoms", "outerwear", "one-pieces") if c in present]
    input_phrase = "both input styles" if len(inputs) == 2 else f"{_word(len(inputs))} input styles"
    return (
        f"{_word(len(rows)).capitalize()} renders in all: the hero above and the "
        f"{_word(len(others))} below. {_word(len(garments)).capitalize()} garment types "
        f"across {_and_list(cats)}, {_word(len(bodies))} body shapes, {input_phrase} a brand "
        f"sends - flat-lay product shots and garments photographed on a model. "
        f"Times are measured, not estimated."
    )


def fast_sentence(rows: list[dict]) -> str:
    """The speed claim, taken from the fastest three measured renders."""
    fastest = sorted(r["seconds"] for r in rows)[:3]
    lo, hi = fastest[0], fastest[-1]
    return (
        f"The three fastest renders here came back in {lo}-{hi} s; the rest of each "
        f"measured time is queue on a shared GPU, so a busy afternoon can double any "
        f"number above."
    )


def render_index() -> str:
    """Read index.html and fill its counts, gallery and table from the data."""
    html = _INDEX.read_text()
    rows = gallery_rows()
    hero = next(r for r in rows if r.get("hero"))
    others = [r for r in rows if not r.get("hero")]
    fills = {
        "<!--HERO-->": f'    <img src="{hero["file"]}" alt="{hero["alt"]}">',
        "<!--HERO_RES-->": f"{hero['w']} &times; {hero['h']}",
        "<!--HERO_TIME-->": str(hero["seconds"]),
        "<!--RES-->": f"{hero['w']}&times;{hero['h']}",
        "<!--COUNTS-->": counts_sentence(rows, others),
        "<!--GALLERY-->": "\n".join(_figure(r) for r in others),
        "<!--TIMES-->": _table_rows(rows),
        "<!--FAST-->": fast_sentence(rows),
    }
    for placeholder, value in fills.items():
        html = html.replace(placeholder, value)
    return html


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """The demo page. Same origin, so the form posts to /tryon directly."""
    if not _INDEX.exists():
        return "<h1>tryon-studio</h1><p>app/index.html is missing from this deployment.</p>"
    return render_index().replace("<body>", "<body>" + _demo_notice_html(), 1)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError) -> JSONResponse:
    """A missing file or field is a person's mistake, so answer in words."""
    missing = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        if loc:
            missing.append(loc[-1])
    if missing:
        detail = (
            "This request is missing "
            + ", ".join(sorted(set(missing)))
            + ". Both a person photo and a garment photo are required."
        )
    else:
        detail = "This request is missing a required field."
    return JSONResponse(status_code=422, content={"detail": detail})


# ---------------------------------------------------------------------------
# What may be served, and what may not
# ---------------------------------------------------------------------------
# Two paths live behind /tryon. The composite engine is our own code over BSD,
# MIT and Apache libraries and loads no third-party model weights, so it is the
# path that may be sold and it is served by default. The research engines
# (IDM-VTON, CC BY-NC-SA 4.0, and the FASHN Space behind it) may not be sold, so
# they stay closed unless the operator opens them on purpose with
# TRYON_DEMO_OPEN=1. Opening the composite path does not open theirs: a stranger
# who finds the URL still cannot produce a render we may not sell.
_DEMO_OPEN = os.environ.get("TRYON_DEMO_OPEN", "") == "1"

_RESEARCH_ENGINES = frozenset({"idm-vton", "fashn"})

_DEMO_NOTICE = (
    "The try-on is closed while a placement fix is verified on this box. What it "
    "serves when open is our own engine: our code over BSD, MIT and Apache "
    "libraries, with no third-party model weights. It places the garment "
    "geometrically, so it reads as a panel rather than wrapping the body, and "
    "there is a pale rim at the outer edge. The research-licensed render stays "
    "closed, and the gallery images are demo artefacts, not what you receive. "
    "It is a working product, not a finished one."
)

_DEMO_CLOSED = (
    "The try-on is closed while a placement fix is verified on this box, and the "
    "research-licensed engine (IDM-VTON, CC BY-NC-SA 4.0) is closed either way "
    "because its renders may not be used commercially. Nothing was processed."
)

_COMPOSITE_NOTICE = (
    "Our own engine: no third-party model weights. The garment is placed "
    "geometrically and pasted as a panel, so it does not wrap the body, folds "
    "and edges are not modelled, and a pale rim can show at the outer edge. A "
    "working product, not a finished one."
)


def _demo_notice_html() -> str:
    return (
        '<div role="status" style="margin:0;padding:10px 16px;'
        "background:#fdf3e7;color:#5a3b12;font:14px/1.5 system-ui,sans-serif;"
        'border-bottom:1px solid #e8d9c3;text-align:center">' + _DEMO_NOTICE + "</div>"
    )


@app.get("/kiosk", response_class=HTMLResponse)
def kiosk() -> str:
    """The shop-floor page: a rail of stored renders plus a photo path.

    The rail costs no compute, and the live path is the same /tryon endpoint,
    gated to the categories this engine can actually dress.
    """
    if not _KIOSK.exists():
        return "<h1>tryon-studio</h1><p>app/kiosk.html is missing from this deployment.</p>"
    html = _KIOSK.read_text()
    catalog = json.loads(_KIOSK_CATALOG.read_text())
    block = "<script>window.__CATALOG__ = " + json.dumps(catalog, ensure_ascii=False) + ";</script>"
    html = html.replace("<!--CATALOG-->", block)
    return html.replace("<body>", "<body>" + _demo_notice_html(), 1)


# The first Pillow release with the upload-decoder fix this service needs.
_PILLOW_PATCHED_FLOOR = (13, 0, 0)


def _pillow_patched() -> bool:
    """Whether the installed Pillow is at or above the patched floor.

    Deliberately a boolean: the version itself never leaves the process, because
    naming the exact build on a public surface tells anyone which one to attack.
    A pre-release or an unparsable version counts as not patched.
    """
    try:
        raw = _dist_version("Pillow")
    except PackageNotFoundError:  # pragma: no cover - metadata missing in odd builds
        return False
    parts = raw.split(".")
    if len(parts) < 3 or not all(part.isdigit() for part in parts[:3]):
        return False
    return tuple(int(part) for part in parts[:3]) >= _PILLOW_PATCHED_FLOOR


_STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _git_head_short() -> str:
    """HEAD's short hash read straight from the repository, without spawning git.

    A subprocess here would need a resolved executable path and trips the linter's
    partial-path rule, and the fallback is only for local runs anyway: the host
    sets an environment variable on a deployed build.
    """
    try:
        repo = Path(__file__).resolve().parents[2]
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head[:7]
        ref = head[5:].strip()
        ref_file = repo / ".git" / ref
        if ref_file.exists():
            return ref_file.read_text().strip()[:7]
        packed = repo / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:7]
    except Exception:  # noqa: BLE001 - a version marker must never break liveness
        return ""
    return ""


def _deployed_commit() -> str:
    """The commit this process was built from, as the host records it.

    Render sets RENDER_GIT_COMMIT on every build; a local run falls back to the
    repository's HEAD, and an unknown is reported as unknown rather than guessed.
    A deploy claim should rest on this line instead of on an inference from what
    the page happens to do.
    """
    for name in ("RENDER_GIT_COMMIT", "GIT_COMMIT", "SOURCE_VERSION"):
        value = os.environ.get(name, "").strip()
        if value:
            return value[:7]
    return _git_head_short() or "unknown"


def _rss_kb() -> int | None:
    """Resident memory of this process in kB, from /proc. None where there is none.

    Added on 19 Dec to answer a measured question: whether the pose model the
    placement fix needs fits on the 512 MB demo box. The number has to come from
    the box that serves, not from a local run.
    """
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


@app.get("/health")
def health() -> dict[str, object]:
    # Extra keys, on purpose. Whether the deployed Pillow is patched decides if
    # the upload decoder is the fixed one, and it cannot be read from anywhere
    # else on a public surface; the commit, the build's start time and whether
    # the real-render path is on decide whether a claim about "the live build"
    # is a fact or an inference.
    return {
        "ok": True,
        "pillow_patched": _pillow_patched(),
        "commit": _deployed_commit(),
        "branch": os.environ.get("RENDER_GIT_BRANCH", "").strip() or "unknown",
        "started_at": _STARTED_AT,
        "real_render": os.environ.get("REAL_RENDER", "") == "1",
        "memory_kb": _rss_kb(),
    }


@app.get("/engines")
def engines() -> dict[str, list[str]]:
    try:
        offered = [name for name, info in available_engines().items() if info["available"]]
    except Exception as exc:  # noqa: BLE001 - no internal details on the public route
        logger.exception("could not inspect engine availability")
        raise HTTPException(status_code=503, detail="Try-on methods are unavailable.") from exc
    return {"engines": sorted(offered)}


_ENABLE = os.environ.get("REAL_RENDER", "") == "1"
_QUEUE = RenderQueue(SpaceBackend() if _ENABLE else None, Path(tempfile.gettempdir()))


@app.post("/render-request")
async def render_request(
    http_request: Request,
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    consent: bool = Form(False),
    adult: bool = Form(False),
) -> JSONResponse:
    _limit(http_request, "render-request", TRYON_LIMIT, TRYON_WINDOW_S)
    if not (consent and adult):
        raise HTTPException(
            status_code=400,
            detail="Both the consent box and the 18-or-over box must be ticked.",
        )
    try:
        slot = Category.parse(category)
        photo_type = GarmentPhotoType.parse(garment_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    paths = []
    for up, name in ((person, "person"), (garment, "garment")):
        img = _decode(up, name, await up.read())
        path = Path(tempfile.gettempdir()) / f"{uuid.uuid4().hex}-{name}.png"
        img.save(path)
        paths.append(path)
    job = _QUEUE.submit(paths[0], paths[1], slot.value, photo_type.value)
    return JSONResponse(job.view())


@app.get("/render-status/{job_id}")
def render_status(job_id: str) -> JSONResponse:
    job = _QUEUE.jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown job. It may have been cleared when the site restarted.",
        )
    return JSONResponse(job.view())


@app.get("/render-result/{job_id}")
def render_result(job_id: str):
    from fastapi.responses import FileResponse

    job = _QUEUE.jobs.get(job_id)
    if job is None or job.result is None:
        raise HTTPException(status_code=404, detail="No image for this job.")
    return FileResponse(job.result, media_type="image/webp")


def _bad_field(exc: str) -> str:
    """Turn a parser's enum message into something a caller can act on."""
    if "garment category" in exc:
        return (
            "That garment category is not one this service knows: use tops, bottoms or one-pieces."
        )
    if "photo type" in exc:
        return "That garment photo type is not one this service knows: use flat-lay or model."
    return exc


MAX_SIDE = 1600  # keeps a phone photo inside the memory of a free instance


def _decode(upload: UploadFile, field: str, raw: bytes) -> Image.Image:
    """Decode an upload to RGB, shrinking anything larger than MAX_SIDE."""
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any decode failure is the caller's input
        # A stranger reads this, so it names the fix and not the decoder's repr.
        # The phrase "not a readable image" is matched by the page's own error text.
        detail = (
            f"The {field} file is not a readable image. Photos straight from an iPhone "
            "camera are HEIC, which this service cannot read: export as JPEG, or take a "
            "screenshot and upload that."
        )
        raise HTTPException(status_code=400, detail=detail) from exc
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


# A generative engine queues on someone else's GPU. These are the words it uses
# when it is busy rather than broken, and the sample shown in place of a failure.
# Only tops: the idm-vton engine cannot dress anything else, and swapping a
# sample for a real refusal would hide that limit.
_BUSY_MARKERS = ("no gpu was available", "quota", "retry later", "busy", "queue")
_SAMPLE_BY_CATEGORY = {Category.TOPS: "tee.png"}


def _is_busy(detail: str) -> bool:
    low = detail.lower()
    return any(marker in low for marker in _BUSY_MARKERS)


def _busy_sample(slot: Category) -> Image.Image | None:
    """A real IDM-VTON render, shown while the engine is busy.

    Only app/samples: those came from the same engine the page names. The
    gallery holds renders from a different model, which would make a "sample
    from this engine" line untrue.
    """
    if slot is not Category.TOPS:
        return None
    path = _APP_DIR / "samples" / _SAMPLE_BY_CATEGORY[slot]
    if not path.exists():
        return None
    try:
        return Image.open(path).convert("RGB").copy()
    except Exception:  # noqa: BLE001 - a missing sample must not break the request
        return None


@app.post("/tryon")
async def tryon(
    http_request: Request,
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    engine: str | None = Form(None),
    consent: bool = Form(False),
    seed: int = Form(42),
    steps: int = Form(30),
) -> JSONResponse:
    _limit(http_request, "tryon", TRYON_LIMIT, TRYON_WINDOW_S)
    # Closed again on 19 Dec: the landmark placement is committed, but the box
    # that serves this page does not have the pose model installed, so the live
    # render still puts a trouser hem over the shoes. A door onto a render that
    # mangles a hem is worse than a closed door; this opens when a live render on
    # this service shows the shoes.
    if not _DEMO_OPEN:
        raise HTTPException(status_code=403, detail=_DEMO_CLOSED)
    person_img = _decode(person, "person", await person.read())
    garment_img = _decode(garment, "garment", await garment.read())
    try:
        slot = Category.parse(category)
        photo_type = GarmentPhotoType.parse(garment_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_bad_field(str(exc))) from exc
    request = TryOnRequest(
        person=person_img,
        garment=garment_img,
        category=slot,
        garment_photo_type=photo_type,
        seed=seed,
        steps=steps,
        consent=consent,
        engine=engine,
    )
    try:
        report = TryOnAgent(engine_name=engine).run(request)
    except (SafetyError, EngineUnavailable, EngineBusy, EngineFailed) as exc:
        # A visitor should never meet a third-party queue as the product. When the
        # engine is merely busy, show a real sample render and say plainly that
        # their photos were not processed. The engine's own words still travel in
        # fallback_reason, for the log.
        # The engine's own type decides; the wording is only a fallback for
        # engines that have not been given a busy case yet.
        busy = isinstance(exc, EngineBusy) or _is_busy(str(exc))
        sample = _busy_sample(slot) if busy else None
        if sample is not None:
            buffer = io.BytesIO()
            sample.save(buffer, format="PNG")
            return JSONResponse(
                {
                    "report": {
                        "engine": engine or "idm-vton",
                        "attempts": 0,
                        "elapsed_s": 0.0,
                        "steps": [],
                        "images": 1,
                        "candidates": [],
                        "best_candidate_attempt": None,
                        "fallback": "sample",
                        "fallback_reason": "engine_busy",
                    },
                    "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            )
        if isinstance(exc, EngineFailed):
            # A pipeline failure is the caller's photo pair, but the reason names
            # internals a prober can use. Same sentence to everyone; the engine's
            # own words go to the log.
            logger.warning("tryon failed for %s: %s", _client_ip(http_request), exc)
            raise HTTPException(status_code=400, detail=FAILED_MESSAGE) from exc
        # Consent and an unknown engine name are the caller's own mistakes, and the
        # message that names them is the fix, not a leak.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not report.images:
        raise HTTPException(status_code=422, detail={"report": report.to_dict()})
    buffer = io.BytesIO()
    report.images[0].save(buffer, format="PNG")
    body: dict[str, object] = {
        "report": report.to_dict(),
        "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }
    if report.engine == "composite":
        # The result says what made it, in the response and not only on the page.
        body["notice"] = _COMPOSITE_NOTICE
    return JSONResponse(body)


# ---------------------------------------------------------------------------
# Live preview
#
# Diffusion cannot be a camera on free compute: one sampling step is 15.6 s on a
# free T4 and a camera frame budget is 200 ms (docs/live-mode.md). So the live
# page is a *preview*: the garment is fitted to the frame with the same geometry
# the composite engine uses, the cut-out is computed once per garment and cached,
# and verification is skipped because there is nothing to verify against a moving
# frame. The button next to it runs the quality engine on the frame the visitor
# chooses. Measured on one vCPU: 7.7 frames/s at 384x512 (docs/live-measured.md).
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402 - kept next to the code that uses it

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import Response  # noqa: E402

from .inputs import segment_garment  # noqa: E402
from .preprocess import garment_crotch_fraction, garment_placement, to_np, warp_garment  # noqa: E402

_LIVE_SIDE = 512
_LIVE_CUTOUTS: dict[str, dict] = {}
_LIVE_PAGE = _APP_DIR / "live.html"


def _preview(person: Image.Image, cut: dict, category: str) -> Image.Image:
    person = person.convert("RGB")
    w, h = person.size
    if max(w, h) > _LIVE_SIDE:
        scale = _LIVE_SIDE / max(w, h)
        person = person.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    base = to_np(person).astype(np.float32)
    crop = cut["crop"]
    crotch = cut["crotch"] if category == "bottoms" else None
    placement = garment_placement(person, category, crotch)
    warped = warp_garment(crop, placement, person.size)
    alpha = cv2.GaussianBlur(warped[:, :, 3].astype(np.float32) / 255.0, (0, 0), 1.5)
    out = base * (1 - alpha[..., None]) + warped[:, :, :3].astype(np.float32) * alpha[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


@app.get("/live", response_class=HTMLResponse)
def live_page() -> str:
    return _LIVE_PAGE.read_text()


@app.post("/live/garment")
async def live_garment(
    http_request: Request,
    garment: UploadFile = File(...),
    category: str = Form("tops"),
) -> JSONResponse:
    _limit(http_request, "live-garment", PREVIEW_LIMIT, PREVIEW_WINDOW_S)
    raw = await garment.read()
    image = _decode(garment, "garment", raw)
    mask, strategy, coverage = segment_garment(image)
    if coverage < 0.20:
        raise HTTPException(
            status_code=400,
            detail=(
                "مش قادر أفصل القطعة عن الخلفية "
                f"({coverage:.0%} من مساحتها). صوّرها على خلفية غلاقة أو لون مختلف."
            ),
        )
    rgb = to_np(image)
    from .preprocess import mask_bbox

    box = mask_bbox(mask)
    crop = np.dstack(
        [
            rgb[box.y : box.y + box.h, box.x : box.x + box.w],
            mask[box.y : box.y + box.h, box.x : box.x + box.w],
        ]
    )
    key = hashlib.sha256(raw).hexdigest()[:16]
    _LIVE_CUTOUTS[key] = {
        "crop": crop,
        "crotch": garment_crotch_fraction(crop[:, :, 3]) if category == "bottoms" else None,
        "strategy": strategy,
        "coverage": round(coverage, 3),
    }
    buffer = io.BytesIO()
    Image.fromarray(crop[:, :, :3]).save(buffer, format="PNG")
    return JSONResponse(
        {
            "garment_id": key,
            "strategy": strategy,
            "coverage": round(coverage, 3),
            "cutout_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    )


@app.post("/live/frame")
async def live_frame(
    http_request: Request,
    frame: UploadFile = File(...),
    garment_id: str = Form(...),
    category: str = Form("tops"),
) -> Response:
    _limit(http_request, "live-frame", PREVIEW_LIMIT, PREVIEW_WINDOW_S)
    cut = _LIVE_CUTOUTS.get(garment_id)
    if cut is None:
        raise HTTPException(
            status_code=400, detail="garment not prepared: POST /live/garment first"
        )
    person = _decode(frame, "frame", await frame.read())
    out = _preview(person, cut, category)
    buffer = io.BytesIO()
    out.save(buffer, format="JPEG", quality=80)
    return Response(content=buffer.getvalue(), media_type="image/jpeg")
