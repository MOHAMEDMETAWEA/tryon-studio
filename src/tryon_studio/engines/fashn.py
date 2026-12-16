
"""FASHN VTON v1.5 engine (Apache-2.0 weights and code).

Optional: requires the ``[fashn]`` extra and the weights. The pipeline object is
built once and reused; loading takes a while, so callers should keep one engine
instance alive.

Two render paths, because the upstream pipeline calls its human parser on every
render before it looks at ``segmentation_free``:

* a flat-lay garment photo is rendered through ``run_parser_free``, which is
  upstream's call with the parser steps removed - neither parser answer is read
  on that path;
* an on-model garment photo needs a garment mask, so it goes through the stand-in
  parser in ``own_parser.py``, which never loads NVIDIA weights.

Weights: https://huggingface.co/fashn-ai/fashn-vton-1.5
Code:    https://github.com/fashn-AI/fashn-vton-1.5
"""

from __future__ import annotations

import os
import time

from ..contracts import TryOnRequest, TryOnResult

DEFAULT_WEIGHTS = os.environ.get("TRYON_FASHN_WEIGHTS", "weights")


class FashnEngine:
    name = "fashn"
    requires_gpu = True

    def __init__(self, weights_dir: str | None = None, device: str | None = None):
        self.weights_dir = weights_dir or DEFAULT_WEIGHTS
        self.device = device
        self._pipeline = None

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

    def run(self, request: TryOnRequest) -> TryOnResult:
        started = time.perf_counter()
        pipeline = self._load()
        photo_type = request.garment_photo_type.value
        if photo_type == "flat-lay":
            # Maskless on a flat-lay reads neither parser answer, so the parser is
            # not called at all. The flag cannot do this on its own: upstream
            # parses before it checks `segmentation_free`.
            from .parser_free import run_parser_free

            output = run_parser_free(
                pipeline,
                person_image=request.person.convert("RGB"),
                garment_image=request.garment.convert("RGB"),
                category=request.category.value,
                garment_photo_type=photo_type,
                num_samples=request.num_samples,
                num_timesteps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
            )
            parser_used = "none"
        else:
            # An on-model garment photo needs its own mask, and the mask comes from
            # the stand-in parser. It has to be told the category before it runs:
            # the pipeline calls it without one.
            parser = getattr(pipeline, "hp_model", None)
            if parser is not None and hasattr(parser, "category_hint"):
                parser.category_hint = request.category.value
            output = pipeline(
                person_image=request.person.convert("RGB"),
                garment_image=request.garment.convert("RGB"),
                category=request.category.value,
                garment_photo_type=photo_type,
                num_samples=request.num_samples,
                num_timesteps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
            )
            parser_used = "stand-in"
        return TryOnResult(
            images=list(output.images),
            engine=self.name,
            elapsed_s=time.perf_counter() - started,
            meta={
                "steps": request.steps,
                "seed": request.seed,
                "weights": self.weights_dir,
                "parser": parser_used,
            },
        )
