"""One-shot try-on plus the checks that decide whether the result is usable."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .contracts import TryOnRequest, TryOnResult
from .engines.base import resolve_engine
from .imageops import change_stats, changed_fraction, crop_to_aspect, sharpness, to_np
from .preprocess import detect_faces, face_detector_available, torso_quad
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
    # Checks that could not run at all: the input gave them nothing to test.
    # These are reported as "unverified", never counted as a pass.
    unverified: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        """pass / unverified / fail - three states, so silence is never a pass."""
        if not self.ok:
            return "fail"
        return "unverified" if self.unverified else "pass"


def verify_result(request: TryOnRequest, result: TryOnResult) -> Verification:
    """Mechanical checks. None of them judge beauty; they catch broken output."""
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    failures: list[str] = []
    unverified: list[str] = []

    if not result.images:
        return Verification(False, {"has_image": False}, {}, ["engine returned no image"])

    out = result.images[0].convert("RGB")
    metrics["output_short_side"] = float(min(out.size))
    metrics["person_short_side"] = float(min(request.person.size))
    # A fixed-size engine returns its own resolution and its own aspect: it
    # reframes the person rather than stretching them. That is measured and
    # reported, not treated as a broken frame - and it is never silently
    # upscaled back, which would hide the resolution the engine actually has.
    # It is a metric, not a check: gating on it made every quality-engine render
    # fail verification while listing no failure at all.
    metrics["size_preserved"] = 1.0 if out.size == request.person.size else 0.0
    checks["sane_size"] = min(out.size) >= 256
    if not checks["sane_size"]:
        failures.append(f"output is too small to use: {out.size}")
    person_ref = crop_to_aspect(request.person, out.size)
    if person_ref.size != out.size:
        person_ref = person_ref.resize(out.size, Image.Resampling.LANCZOS)

    quad = torso_quad(person_ref, request.category.value)
    x0, y0 = int(quad[:, 0].min()), int(quad[:, 1].min())
    x1, y1 = int(quad[:, 0].max()), int(quad[:, 1].max())
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(out.width, x1), min(out.height, y1)

    if x1 - x0 >= 8 and y1 - y0 >= 8:
        person_crop = person_ref.crop((x0, y0, x1, y1))
        out_crop = out.crop((x0, y0, x1, y1))
    else:
        person_crop, out_crop = person_ref, out
    changed = changed_fraction(person_crop, out_crop)
    coverage, mean_delta = change_stats(person_crop, out_crop)
    metrics["torso_changed_fraction"] = changed
    metrics["torso_coverage"] = coverage
    metrics["torso_mean_delta"] = mean_delta

    # A garment has to land across the torso, not as a patch. Share, coverage and
    # strength are checked together: a small bright sticker passes share but not
    # coverage, and a faint wash passes coverage but not strength.
    #
    # There is deliberately no upper bound on how much of the torso changed: a
    # shirt that covers the torso is supposed to change all of it, and a 0.95 cap
    # was rejecting good renders (a 30-step FASHN shirt came back at change 0.951
    # and failed). The "the person is gone" case is caught by the whole-frame
    # check below, which is what that cap was standing in for.
    applied = changed >= 0.02 and coverage >= 0.35 and mean_delta >= 20.0
    checks["garment_applied"] = applied
    if not applied:
        failures.append(
            f"garment did not land on the torso: change {changed:.3f}, "
            f"coverage {coverage:.3f}, mean delta {mean_delta:.1f}"
        )

    whole_changed = changed_fraction(person_ref, out)
    metrics["frame_changed_fraction"] = whole_changed
    checks["frame_preserved"] = whole_changed <= 0.90
    if not checks["frame_preserved"]:
        failures.append(
            f"almost the whole frame changed ({whole_changed:.3f}): the person is not preserved"
        )

    sharp = sharpness(out)
    metrics["sharpness"] = sharp
    checks["not_blurred"] = sharp > 5.0
    if not checks["not_blurred"]:
        failures.append(f"output is nearly flat (sharpness {sharp:.1f})")

    detector = face_detector_available()
    metrics["face_detector_available"] = 1.0 if detector else 0.0
    faces_before = len(detect_faces(person_ref)) if detector else 0
    faces_after = len(detect_faces(out)) if detector else 0
    metrics["faces_before"] = float(faces_before)
    metrics["faces_after"] = float(faces_after)
    if not detector:
        metrics["face_verified"] = 0.0
        unverified.append(
            "face_preserved: this OpenCV build has no face cascade, so face "
            "preservation could not be tested at all"
        )
    elif faces_before:
        checks["face_preserved"] = faces_after >= 1
        metrics["face_verified"] = 1.0
        if not checks["face_preserved"]:
            failures.append("the face is no longer detectable in the output")
    else:
        # No face in the source means the check tested nothing. Calling that a
        # pass is how a render with a destroyed face gets through: the previous
        # version did exactly that. Unverified, explicitly.
        metrics["face_verified"] = 0.0
        unverified.append(
            "face_preserved: no face was detected in the source person image, "
            "so face preservation was not tested"
        )

    return Verification(all(checks.values()), checks, metrics, failures, unverified)


def images_equal(a: Image.Image, b: Image.Image) -> bool:
    return np.array_equal(to_np(a), to_np(b))
