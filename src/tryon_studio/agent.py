"""The agent loop: look, decide, act, check, retry, report.

This is the part that makes the project an agent rather than a function call.
It has no language model and no network access; it is a small deterministic
controller that inspects the inputs, picks an engine, runs it, verifies the
output, and retries with a different seed when the checks fail. Every step is
recorded so the CLI and the API can show what happened.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .contracts import TryOnRequest
from .engines.base import resolve_engine
from .pipeline import run_tryon, verify_result
from .preprocess import detect_faces, garment_cutout, guess_category


@dataclass
class Step:
    name: str
    ok: bool
    detail: str
    seconds: float = 0.0


@dataclass
class AgentReport:
    steps: list[Step] = field(default_factory=list)
    images: list = field(default_factory=list)
    engine: str = ""
    attempts: int = 0
    elapsed_s: float = 0.0

    def add(self, name: str, ok: bool, detail: str, seconds: float = 0.0) -> None:
        self.steps.append(Step(name, ok, detail, round(seconds, 3)))

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "attempts": self.attempts,
            "elapsed_s": round(self.elapsed_s, 2),
            "steps": [asdict(s) for s in self.steps],
            "images": len(self.images),
        }


class TryOnAgent:
    def __init__(self, engine=None, engine_name: str | None = None, max_attempts: int = 2):
        self.engine = engine
        self.engine_name = engine_name
        self.max_attempts = max_attempts

    def run(self, request: TryOnRequest) -> AgentReport:
        started = time.perf_counter()
        report = AgentReport()

        t = time.perf_counter()
        faces = detect_faces(request.person)
        mask, box = garment_cutout(request.garment)
        guessed = guess_category(request.garment, mask)
        report.add(
            "analyse",
            True,
            f"{len(faces)} face(s) in the person photo, garment cut-out "
            f"{box.w}x{box.h}, guessed category {guessed!r}",
            time.perf_counter() - t,
        )

        engine = self.engine or resolve_engine(request.engine or self.engine_name)
        report.engine = engine.name
        report.add(
            "plan",
            True,
            f"engine {engine.name!r} ({'needs a GPU' if engine.requires_gpu else 'CPU baseline'})",
        )

        for attempt in range(1, self.max_attempts + 1):
            report.attempts = attempt
            attempt_request = TryOnRequest(
                **{**request.__dict__, "seed": request.seed + attempt - 1}
            )
            t = time.perf_counter()
            result = run_tryon(attempt_request, engine=engine)
            run_s = time.perf_counter() - t
            check = verify_result(attempt_request, result)
            detail = ", ".join(f"{k}={'ok' if v else 'fail'}" for k, v in check.checks.items())
            report.add(f"attempt {attempt}", check.ok, detail, run_s)
            if check.ok:
                report.images = result.images
                report.add(
                    "report",
                    True,
                    f"{len(result.images)} image(s) from {engine.name} in {result.elapsed_s:.1f}s",
                )
                report.elapsed_s = time.perf_counter() - started
                return report
            report.add("verify", False, "; ".join(check.failures), 0.0)

        report.add("report", False, "no attempt passed verification")
        report.elapsed_s = time.perf_counter() - started
        return report
