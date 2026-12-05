"""Minimal HTTP service.

Run with:  uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000

The API is deliberately boring: one endpoint that takes two files and a form,
returns one PNG plus the agent report.
"""

from __future__ import annotations

import base64
import io

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from .agent import TryOnAgent
from .contracts import Category, GarmentPhotoType, TryOnRequest
from .engines.base import available_engines
from .safety import SafetyError

app = FastAPI(title="tryon-studio", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engines": available_engines()}


@app.get("/engines")
def engines() -> dict:
    return available_engines()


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
    person_img = Image.open(io.BytesIO(await person.read())).convert("RGB")
    garment_img = Image.open(io.BytesIO(await garment.read())).convert("RGB")
    request = TryOnRequest(
        person=person_img,
        garment=garment_img,
        category=Category.parse(category),
        garment_photo_type=GarmentPhotoType(garment_type),
        seed=seed,
        steps=steps,
        consent=consent,
        engine=engine,
    )
    try:
        report = TryOnAgent(engine_name=engine).run(request)
    except SafetyError as exc:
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
