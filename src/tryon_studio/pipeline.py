"""One-shot try-on plus the checks that decide whether the result is usable."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .contracts import TryOnRequest, TryOnResult
from .engines.base import resolve_engine
from .imageops import change_stats, changed_fraction, sharpness, to_np
from .preprocess import detect_faces, torso_quad
from .safety import check_request


def run_tryon(request: TryOnRequest, engine=None, engine_name: str | None = None) -> TryOnResult:
    """Validate, run one engine, return the images. Raises on rule breaks."""
    check_request(request)
    engine = engine or resolve_engine(request.engine or engine_name)
    result = engine.run(request)
    result.meta.setdefault("engine_requires_gpu", engine.requires_gpu)
    return result


@dataclass
class Verification:
    ok: bool
    checks: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def verify_result(request: TryOnRequest, result: TryOnResult) -> Verification:
    """Mechanical checks. None of them judge beauty; they catch broken output."""
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    failures: list[str] = []

    if not result.images:
        return Verification(False, {"has_image": False}, {}, ["engine returned no image"])

    out = result.images[0].convert("RGB")
    metrics["output_short_side"] = float(min(out.size))
    metrics["person_short_side"] = float(min(request.person.size))
    checks["size_preserved"] = out.size == request.person.size
    aspect_out = out.width / out.height
    aspect_in = request.person.width / request.person.height
    checks["aspect_preserved"] = abs(aspect_out - aspect_in) / aspect_in <= 0.02
    if not checks["aspect_preserved"]:
        failures.append(f"output aspect {aspect_out:.3f} does not match person {aspect_in:.3f}")
    # An engine may return a smaller image than the person (a fixed-size model
    # does). That is recorded as a resolution metric, not treated as a broken
    # frame; upscaling it silently would hide the loss.

    quad = torso_quad(request.person, request.category.value)
    x0, y0 = int(quad[:, 0].min()), int(quad[:, 1].min())
    x1, y1 = int(quad[:, 0].max()), int(quad[:, 1].max())
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(out.width, x1), min(out.height, y1)

    if x1 - x0 >= 8 and y1 - y0 >= 8:
        person_crop = request.person.crop((x0, y0, x1, y1))
        out_crop = out.crop((x0, y0, x1, y1))
    else:
        person_crop, out_crop = request.person, out
    changed = changed_fraction(person_crop, out_crop)
    coverage, mean_delta = change_stats(person_crop, out_crop)
    metrics["torso_changed_fraction"] = changed
    metrics["torso_coverage"] = coverage
    metrics["torso_mean_delta"] = mean_delta

    # A garment has to land across the torso, not as a patch. Share, coverage and
    # strength are checked together: a small bright sticker passes share but not
    # coverage, and a faint wash passes coverage but not strength.
    applied = 0.02 <= changed <= 0.95 and coverage >= 0.35 and mean_delta >= 20.0
    checks["garment_applied"] = applied
    if not applied:
        failures.append(
            f"garment did not land on the torso: change {changed:.3f}, "
            f"coverage {coverage:.3f}, mean delta {mean_delta:.1f}"
        )

    sharp = sharpness(out)
    metrics["sharpness"] = sharp
    checks["not_blurred"] = sharp > 5.0
    if not checks["not_blurred"]:
        failures.append(f"output is nearly flat (sharpness {sharp:.1f})")

    faces_before = len(detect_faces(request.person))
    faces_after = len(detect_faces(out))
    metrics["faces_before"] = float(faces_before)
    metrics["faces_after"] = float(faces_after)
    checks["face_preserved"] = faces_after >= min(1, faces_before) if faces_before else True
    if not checks["face_preserved"]:
        failures.append("the face is no longer detectable in the output")

    return Verification(all(checks.values()), checks, metrics, failures)


def images_equal(a: Image.Image, b: Image.Image) -> bool:
    return np.array_equal(to_np(a), to_np(b))
