"""FASHN VTON v1.5 engine (Apache-2.0 weights and code).

Optional: requires the ``[fashn]`` extra and the weights. The pipeline object is
built once and reused; loading takes a while, so callers should keep one engine
instance alive.

Weights: https://huggingface.co/fashn-ai/fashn-vton-1.5
Code:    https://github.com/fashn-AI/fashn-vton-1.5
"""

from __future__ import annotations

import os
import time

import numpy as np

from ..contracts import TryOnRequest, TryOnResult

DEFAULT_WEIGHTS = os.environ.get("TRYON_FASHN_WEIGHTS", "weights")

# Which label a category writes into the parse map the pipeline consumes. The
# ids are the 18-class scheme the FASHN checkpoint was trained against; the
# pipeline masks every pixel carrying a label in the category's body coverage,
# so writing the garment's own label is how a region becomes a mask.
CATEGORY_LABEL = {"tops": 3, "bottoms": 6, "one-pieces": 4}


class FashnEngine:
    name = "fashn"
    requires_gpu = True

    def __init__(self, weights_dir: str | None = None, device: str | None = None):
        self.weights_dir = weights_dir or DEFAULT_WEIGHTS
        self.device = device
        self._pipeline = None
        # The region the garment replaces, as a boolean HxW mask in the person
        # photo's size. A caller that has pose keypoints sets it; with no mask
        # the engine keeps today's behaviour exactly - maskless inference on the
        # stand-in's whole-person answer.
        self.region_mask: np.ndarray | None = None

    def available(self) -> tuple[bool, str]:
        # The shim has to be in place before fashn_vton is imported here too:
        # its pipeline module imports the NVIDIA-licensed parser at import time,
        # so without the shim a machine that does not have that package looks
        # like it does not have fashn_vton either. Found on a real GPU run.
        from .own_parser import install_shim

        install_shim()
        try:
            import fashn_vton  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - probe must never raise
            # any import-time failure (missing lib, broken CUDA build) means unusable
            return False, f"fashn-vton is not importable ({type(exc).__name__}: {exc})"
        if not os.path.isdir(self.weights_dir):
            return (
                False,
                f"weights not found at {self.weights_dir!r}; run scripts/download_weights.py",
            )
        return True, "FASHN VTON v1.5"

    def _load(self):
        if self._pipeline is None:
            # Before fashn_vton is imported: its pipeline module imports the
            # human-parser package at import time, and that package's model
            # inherits NVIDIA's SegFormer licence. The shim answers those
            # imports with our own segmenter, so no NVIDIA weights are
            # downloaded or loaded.
            from .own_parser import install_shim

            install_shim()
            from fashn_vton import TryOnPipeline

            kwargs = {"weights_dir": self.weights_dir}
            if self.device:
                kwargs["device"] = self.device
            self._pipeline = TryOnPipeline(**kwargs)
        return self._pipeline

    def region_label_map(self, category: str) -> np.ndarray | None:
        """The region as the parse map the pipeline expects, or None."""
        if self.region_mask is None:
            return None
        label = CATEGORY_LABEL.get(category, CATEGORY_LABEL["tops"])
        mask = np.asarray(self.region_mask)
        # A boolean mask and a 0..255 mask both mean the same thing here; a
        # bare `> 127` reads a boolean True as zero and returns an empty region.
        region = mask if mask.dtype == bool else mask > 127
        return region.astype(np.uint8) * label

    def run(self, request: TryOnRequest) -> TryOnResult:
        started = time.perf_counter()
        pipeline = self._load()
        # The stand-in parser needs to know which garment label to write. The
        # pipeline calls it without the category, so hand it over first.
        parser = getattr(pipeline, "hp_model", None)
        if parser is not None and hasattr(parser, "category_hint"):
            parser.category_hint = request.category.value
        # With a region mask the pipeline is given the region the garment
        # replaces instead of the stand-in's whole-person blob, and masking is
        # switched on so that answer is actually used. Without one, nothing
        # about this call changes.
        label_map = self.region_label_map(request.category.value)
        if label_map is not None and parser is not None:
            parser.predict = lambda _image: label_map
        output = pipeline(
            person_image=request.person.convert("RGB"),
            garment_image=request.garment.convert("RGB"),
            category=request.category.value,
            garment_photo_type=request.garment_photo_type.value,
            num_samples=request.num_samples,
            num_timesteps=request.steps,
            guidance_scale=request.guidance_scale,
            seed=request.seed,
            segmentation_free=label_map is None,
        )
        return TryOnResult(
            images=list(output.images),
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta={
                "steps": request.steps,
                "seed": request.seed,
                "weights": self.weights_dir,
                "parser": "region" if label_map is not None else "stand-in",
            },
        )
