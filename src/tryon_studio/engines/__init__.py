"""Engine registry.

``composite`` always works (CPU, no weights). ``fashn`` needs the optional
``[fashn]`` extra and, in practice, a GPU.
"""

from __future__ import annotations

from .base import EngineUnavailable, available_engines, get_engine, resolve_engine

__all__ = ["EngineUnavailable", "available_engines", "get_engine", "resolve_engine"]
