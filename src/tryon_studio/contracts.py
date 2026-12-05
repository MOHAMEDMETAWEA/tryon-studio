"""Shared data types and the engine contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from PIL import Image


class Category(str, Enum):
    """Garment slots the pipeline understands."""

    TOPS = "tops"
    BOTTOMS = "bottoms"
    ONE_PIECES = "one-pieces"

    @classmethod
    def parse(cls, value: str | Category) -> Category:
        if isinstance(value, Category):
            return value
        key = str(value).strip().lower().replace("_", "-").replace(" ", "-")
        aliases = {
            "top": cls.TOPS,
            "shirt": cls.TOPS,
            "upper": cls.TOPS,
            "bottom": cls.BOTTOMS,
            "pants": cls.BOTTOMS,
            "lower": cls.BOTTOMS,
            "dress": cls.ONE_PIECES,
            "one-piece": cls.ONE_PIECES,
            "onepiece": cls.ONE_PIECES,
            "full": cls.ONE_PIECES,
        }
        if key in {c.value for c in cls}:
            return cls(key)
        if key in aliases:
            return aliases[key]
        raise ValueError(f"unknown garment category: {value!r}")


class GarmentPhotoType(str, Enum):
    MODEL = "model"  # garment photographed on a person
    FLAT_LAY = "flat-lay"  # product shot on a plain background

    @classmethod
    def parse(cls, value: str | GarmentPhotoType) -> GarmentPhotoType:
        if isinstance(value, GarmentPhotoType):
            return value
        key = str(value).strip().lower().replace("_", "-").replace(" ", "-")
        aliases = {
            "worn": cls.MODEL,
            "on-model": cls.MODEL,
            "onmodel": cls.MODEL,
            "person": cls.MODEL,
            "flat": cls.FLAT_LAY,
            "flatlay": cls.FLAT_LAY,
            "product": cls.FLAT_LAY,
            "product-shot": cls.FLAT_LAY,
            "packshot": cls.FLAT_LAY,
            "ghost": cls.FLAT_LAY,
        }
        if key in {c.value for c in cls}:
            return cls(key)
        if key in aliases:
            return aliases[key]
        raise ValueError(f"unknown garment photo type: {value!r}")


@dataclass
class TryOnRequest:
    person: Image.Image
    garment: Image.Image
    category: Category
    garment_photo_type: GarmentPhotoType = GarmentPhotoType.MODEL
    seed: int = 42
    num_samples: int = 1
    steps: int = 30
    guidance_scale: float = 1.5
    consent: bool = False
    engine: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TryOnResult:
    images: list[Image.Image]
    engine: str
    elapsed_s: float
    meta: dict[str, Any] = field(default_factory=dict)


class Engine(Protocol):
    """Anything that can turn a request into images."""

    name: str
    requires_gpu: bool

    def available(self) -> tuple[bool, str]:
        """Return (usable, reason). Never raises."""

    def run(self, request: TryOnRequest) -> TryOnResult: ...
