"""Engine lookup and resolution."""

from __future__ import annotations

from ..contracts import Engine


class EngineUnavailable(RuntimeError):
    """Raised when a requested engine cannot run on this machine."""


class EngineFailed(RuntimeError):
    """Raised when an engine ran but could not produce a real try-on.

    This exists so an engine can refuse. The alternative - returning the input
    person unchanged and calling it a result - is the one failure mode a
    try-on product must never have.
    """


class EngineBusy(EngineFailed):
    """The engine could not run because its shared hardware was not available.

    A spent quota, a queue, a paused or unreachable Space: none of these says
    anything about the caller's images. They are raised as their own type so the
    API can show a sample render and tell the visitor their photos were not
    processed, instead of telling them the try-on failed on their photos.
    """


def _classes() -> dict[str, type]:
    from .composite import CompositeEngine
    from .fashn import FashnEngine
    from .fashn_space import FashnSpaceEngine
    from .idm_vton import IdmVtonEngine

    return {
        "composite": CompositeEngine,
        "fashn": FashnEngine,
        "fashn-space": FashnSpaceEngine,
        "idm-vton": IdmVtonEngine,
    }


def get_engine(name: str, **kwargs) -> Engine:
    classes = _classes()
    key = (name or "").strip().lower()
    if key not in classes:
        raise EngineUnavailable(f"unknown engine {name!r}; choose one of {sorted(classes)}")
    engine = classes[key](**kwargs)
    ok, reason = engine.available()
    if not ok:
        raise EngineUnavailable(f"engine {key!r} is not usable here: {reason}")
    return engine


def available_engines() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, cls in _classes().items():
        engine = cls()
        ok, reason = engine.available()
        out[name] = {"available": ok, "reason": reason, "requires_gpu": engine.requires_gpu}
    return out


def resolve_engine(requested: str | None = None) -> Engine:
    """Pick the best engine this machine can run.

    Explicit request wins if it works. Otherwise prefer the quality engine when
    a CUDA device is present, and fall back to the CPU baseline.
    """
    if requested:
        return get_engine(requested)
    if cuda_available():
        return get_engine("fashn")
    return get_engine("composite")


def cuda_available() -> bool:
    """True when torch is installed and sees a CUDA device. Never raises."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())
