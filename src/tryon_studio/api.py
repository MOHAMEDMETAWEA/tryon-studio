"""Minimal HTTP service.

Run with:  uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000

The API is deliberately boring: one endpoint that takes two files and a form,
returns one PNG plus the agent report.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import EngineFailed, EngineUnavailable, available_engines
from .queue_render import RenderQueue, SpaceBackend
from .safety import SafetyError

app = FastAPI(title="tryon-studio", version="0.1.0")
_APP_DIR = Path(__file__).resolve().parents[2] / "app"
_INDEX = _APP_DIR / "index.html"


app.mount("/gallery", StaticFiles(directory=_APP_DIR / "gallery"), name="gallery")
# The engine's own renders, served as files rather than embedded blobs, so a
# visitor can open one full size. Kept separate from /gallery so that nothing
# on the page can confuse a generated photograph with the CPU composite.
app.mount("/gallery-real", StaticFiles(directory=_APP_DIR / "gallery-real"), name="gallery-real")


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
    return render_index()


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError) -> JSONResponse:
    """A missing file or field is a person's mistake, so answer in words."""
    missing = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        if loc:
            missing.append(loc[-1])
    if missing:
        detail = "This request is missing " + ", ".join(sorted(set(missing))) + ". Both a person photo and a garment photo are required."
    else:
        detail = "This request is missing a required field."
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engines": available_engines()}


@app.get("/engines")
def engines() -> dict:
    return available_engines()


_ENABLE = os.environ.get("REAL_RENDER", "") == "1"
_QUEUE = RenderQueue(SpaceBackend() if _ENABLE else None, Path(tempfile.gettempdir()))


@app.post("/render-request")
async def render_request(
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    consent: bool = Form(False),
    adult: bool = Form(False),
) -> JSONResponse:
    if not (consent and adult):
        raise HTTPException(
            status_code=400, detail="Both the consent box and the 18-or-over box must be ticked."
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
            status_code=404, detail="Unknown job. It may have been cleared when the site restarted."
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
        return "That garment category is not one this service knows: use tops, bottoms or one-pieces."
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
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    engine: str | None = Form(None),
    consent: bool = Form(False),
    seed: int = Form(42),
    steps: int = Form(30),
) -> JSONResponse:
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
    except (SafetyError, EngineUnavailable, EngineFailed) as exc:
        # A visitor should never meet a third-party queue as the product. When the
        # engine is merely busy, show a real sample render and say plainly that
        # their photos were not processed. The engine's own words still travel in
        # fallback_reason, for the log.
        sample = _busy_sample(slot) if _is_busy(str(exc)) else None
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
                        "fallback_reason": str(exc),
                    },
                    "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not report.images:
        raise HTTPException(status_code=422, detail={"report": report.to_dict()})
    buffer = io.BytesIO()
    report.images[0].save(buffer, format="PNG")
    return JSONResponse(
        {
            "report": report.to_dict(),
            "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    )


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
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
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
    garment: UploadFile = File(...), category: str = Form("tops")
) -> JSONResponse:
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
    crop = np.dstack([
        rgb[box.y : box.y + box.h, box.x : box.x + box.w],
        mask[box.y : box.y + box.h, box.x : box.x + box.w],
    ])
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
    frame: UploadFile = File(...),
    garment_id: str = Form(...),
    category: str = Form("tops"),
) -> Response:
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

"""Minimal HTTP service.

Run with:  uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000

The API is deliberately boring: one endpoint that takes two files and a form,
returns one PNG plus the agent report.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import EngineFailed, EngineUnavailable, available_engines
from .queue_render import RenderQueue, SpaceBackend
from .safety import SafetyError

app = FastAPI(title="tryon-studio", version="0.1.0")
_APP_DIR = Path(__file__).resolve().parents[2] / "app"
_INDEX = _APP_DIR / "index.html"


app.mount("/gallery", StaticFiles(directory=_APP_DIR / "gallery"), name="gallery")
# The engine's own renders, served as files rather than embedded blobs, so a
# visitor can open one full size. Kept separate from /gallery so that nothing
# on the page can confuse a generated photograph with the CPU composite.
app.mount("/gallery-real", StaticFiles(directory=_APP_DIR / "gallery-real"), name="gallery-real")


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
    return render_index()


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError) -> JSONResponse:
    """A missing file or field is a person's mistake, so answer in words."""
    missing = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        if loc:
            missing.append(loc[-1])
    if missing:
        detail = "This request is missing " + ", ".join(sorted(set(missing))) + ". Both a person photo and a garment photo are required."
    else:
        detail = "This request is missing a required field."
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engines": available_engines()}


@app.get("/engines")
def engines() -> dict:
    return available_engines()


_ENABLE = os.environ.get("REAL_RENDER", "") == "1"
_QUEUE = RenderQueue(SpaceBackend() if _ENABLE else None, Path(tempfile.gettempdir()))


@app.post("/render-request")
async def render_request(
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    consent: bool = Form(False),
    adult: bool = Form(False),
) -> JSONResponse:
    if not (consent and adult):
        raise HTTPException(
            status_code=400, detail="Both the consent box and the 18-or-over box must be ticked."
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
            status_code=404, detail="Unknown job. It may have been cleared when the site restarted."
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
        return "That garment category is not one this service knows: use tops, bottoms or one-pieces."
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
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    engine: str | None = Form(None),
    consent: bool = Form(False),
    seed: int = Form(42),
    steps: int = Form(30),
) -> JSONResponse:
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
    except (SafetyError, EngineUnavailable, EngineFailed) as exc:
        # A visitor should never meet a third-party queue as the product. When the
        # engine is merely busy, show a real sample render and say plainly that
        # their photos were not processed. The engine's own words still travel in
        # fallback_reason, for the log.
        sample = _busy_sample(slot) if _is_busy(str(exc)) else None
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
                        "fallback_reason": str(exc),
                    },
                    "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not report.images:
        raise HTTPException(status_code=422, detail={"report": report.to_dict()})
    buffer = io.BytesIO()
    report.images[0].save(buffer, format="PNG")
    return JSONResponse(
        {
            "report": report.to_dict(),
            "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    )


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
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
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
    garment: UploadFile = File(...), category: str = Form("tops")
) -> JSONResponse:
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
    crop = np.dstack([
        rgb[box.y : box.y + box.h, box.x : box.x + box.w],
        mask[box.y : box.y + box.h, box.x : box.x + box.w],
    ])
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
    frame: UploadFile = File(...),
    garment_id: str = Form(...),
    category: str = Form("tops"),
) -> Response:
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

# visitor can open one full size. Kept separate from /gallery so that nothing
# on the page can confuse a generated photograph with the CPU composite.
app.mount("/gallery-real", StaticFiles(directory=_APP_DIR / "gallery-real"), name="gallery-real")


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
    return render_index()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engines": available_engines()}


@app.get("/engines")
def engines() -> dict:
    return available_engines()


_ENABLE = os.environ.get("REAL_RENDER", "") == "1"
_QUEUE = RenderQueue(SpaceBackend() if _ENABLE else None, Path(tempfile.gettempdir()))


@app.post("/render-request")
async def render_request(
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    consent: bool = Form(False),
    adult: bool = Form(False),
) -> JSONResponse:
    if not (consent and adult):
        raise HTTPException(
            status_code=400, detail="Both the consent box and the 18-or-over box must be ticked."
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
            status_code=404, detail="Unknown job. It may have been cleared when the site restarted."
        )
    return JSONResponse(job.view())


@app.get("/render-result/{job_id}")
def render_result(job_id: str):
    from fastapi.responses import FileResponse

    job = _QUEUE.jobs.get(job_id)
    if job is None or job.result is None:
        raise HTTPException(status_code=404, detail="No image for this job.")
    return FileResponse(job.result, media_type="image/webp")


MAX_SIDE = 1600  # keeps a phone photo inside the memory of a free instance


def _decode(upload: UploadFile, field: str, raw: bytes) -> Image.Image:
    """Decode an upload to RGB, shrinking anything larger than MAX_SIDE."""
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any decode failure is the caller's input
        detail = f"{field} is not a readable image: {exc}"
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
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("tops"),
    garment_type: str = Form("model"),
    engine: str | None = Form(None),
    consent: bool = Form(False),
    seed: int = Form(42),
    steps: int = Form(30),
) -> JSONResponse:
    person_img = _decode(person, "person", await person.read())
    garment_img = _decode(garment, "garment", await garment.read())
    try:
        slot = Category.parse(category)
        photo_type = GarmentPhotoType.parse(garment_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
    except (SafetyError, EngineUnavailable, EngineFailed) as exc:
        # A visitor should never meet a third-party queue as the product. When the
        # engine is merely busy, show a real sample render and say plainly that
        # their photos were not processed. The engine's own words still travel in
        # fallback_reason, for the log.
        sample = _busy_sample(slot) if _is_busy(str(exc)) else None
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
                        "fallback_reason": str(exc),
                    },
                    "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not report.images:
        raise HTTPException(status_code=422, detail={"report": report.to_dict()})
    buffer = io.BytesIO()
    report.images[0].save(buffer, format="PNG")
    return JSONResponse(
        {
            "report": report.to_dict(),
            "image_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    )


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
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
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
    garment: UploadFile = File(...), category: str = Form("tops")
) -> JSONResponse:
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
    crop = np.dstack([
        rgb[box.y : box.y + box.h, box.x : box.x + box.w],
        mask[box.y : box.y + box.h, box.x : box.x + box.w],
    ])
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
    frame: UploadFile = File(...),
    garment_id: str = Form(...),
    category: str = Form("tops"),
) -> Response:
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

