"""
refine.py - generate -> measure -> (colour-fix) -> gate -> retry.

Engine-agnostic: pass any callable
    engine_fn(person_rgb, garment_rgb, seed, steps) -> np.ndarray (RGB uint8)
so it wraps the `composite` and `fashn` engines alike. Returns the best attempt
and a JSON-serialisable report (every attempt, its metrics and why it failed).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .colorfix import correct_garment_color
from .metrics import Result, changed_mask, evaluate_pair, passes

EngineFn = Callable[[np.ndarray, np.ndarray, int, int | None], np.ndarray]


@dataclass
class Attempt:
    seed: int
    steps: int | None
    passed: bool
    reasons: list[str]
    color_fixed: bool
    metrics: dict
    score: float = 0.0


@dataclass
class RefineReport:
    ok: bool
    best_index: int
    attempts: list[Attempt] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "best_index": self.best_index,
            "attempts": [a.__dict__ for a in self.attempts],
        }


def _score(r: Result) -> float:
    """Lower is better. Failed region detection is worst."""
    m = r.metrics
    if not m.get("region_ok", False):
        return 1e6
    s = m.get("delta_e00", 50.0)
    s += (1.0 - m.get("preserve_ssim", 0.0)) * 60.0
    if m.get("text_has_text"):
        s += (1.0 - m.get("text_recall", 0.0)) * 20.0
    return float(s)


def refine(
    engine_fn: EngineFn,
    person: np.ndarray,
    garment: np.ndarray,
    seeds: Sequence[int] = (0, 1, 2),
    steps_schedule: Sequence[int | None] = (None,),
    color_fix: bool = True,
    use_text: bool = False,
    gate_kwargs: dict | None = None,
) -> tuple[np.ndarray, RefineReport]:
    gate_kwargs = gate_kwargs or {}
    attempts: list[Attempt] = []
    images: list[np.ndarray] = []

    plan = [(s, st) for st in steps_schedule for s in seeds]
    for seed, steps in plan:
        out = engine_fn(person, garment, seed, steps)
        res = evaluate_pair(person, garment, out, case_id=f"seed{seed}", use_text=use_text)
        ok, why = passes(res, **gate_kwargs)
        fixed = False

        only_colour = why and all(w.startswith("colour drift") for w in why)
        if not ok and color_fix and only_colour:
            mask = changed_mask(person, out)
            out2, info = correct_garment_color(out, garment, mask)
            if info["applied"]:
                res2 = evaluate_pair(
                    person,
                    garment,
                    out2,
                    case_id=f"seed{seed}+fix",
                    garment_mask=mask,
                    use_text=use_text,
                )
                ok2, why2 = passes(res2, **gate_kwargs)
                if _score(res2) < _score(res):
                    out, res, ok, why, fixed = out2, res2, ok2, why2, True

        attempts.append(Attempt(seed, steps, ok, why, fixed, res.flat(), _score(res)))
        images.append(out)
        if ok:
            return out, RefineReport(True, len(attempts) - 1, attempts)

    best = min(range(len(attempts)), key=lambda i: attempts[i].score)
    return images[best], RefineReport(False, best, attempts)
