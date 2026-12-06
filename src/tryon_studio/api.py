"""Minimal HTTP service.

Run with:  uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000

The API is deliberately boring: one endpoint that takes two files and a form,
returns one PNG plus the agent report.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import EngineFailed, EngineUnavailable, available_engines
from .safety import SafetyError

app = FastAPI(title="tryon-studio", version="0.1.0")
_APP_DIR = Path(__file__).resolve().parents[2] / "app"
_INDEX = _APP_DIR / "index.html"


app.mount("/gallery", StaticFiles(directory=_APP_DIR / "gallery"), name="gallery")
# The engine's own renders, served as files rather than embedded blobs, so a
# visitor can open one full size. Kept separate from /gallery so that nothing
# on the page can confuse a generated photograph with the CPU composite.
app.mount("/gallery-real", StaticFiles(directory=_APP_DIR / "gallery-real"), name="gallery-real")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """The demo page. Same origin, so the form posts to /tryon directly."""
    if not _INDEX.exists():
        return "<h1>tryon-studio</h1><p>app/index.html is missing from this deployment.</p>"
    return _INDEX.read_text()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engines": available_engines()}


@app.get("/engines")
def engines() -> dict:
    return available_engines()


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
