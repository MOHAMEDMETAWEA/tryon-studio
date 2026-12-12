# Licences: what is safe to ship

Checked December 2026. Not legal advice.

## This project

Apache-2.0.

## The quality engine: FASHN VTON v1.5

* Weights and code: Apache-2.0 on the model page. Corrected 7 Dec 2026: "commercial use
  permitted" was not established for the whole pipeline. The FASHN parser inherits
  NVIDIA's SegFormer licence (https://github.com/NVlabs/SegFormer/blob/master/LICENSE,
  section 3.3: non-commercial, research or evaluation only). Our own parser shim
  replaces it locally, but the page renders came from the hosted Space. Unconfirmed.
  https://huggingface.co/fashn-ai/fashn-vton-1.5
  https://github.com/fashn-AI/fashn-vton-1.5
* Model: 972M-parameter MMDiT, pixel space, mask-free by default. The model card says 576x864
  output; the pipeline in this repository returns **576x768**, which is the size every render in
  `app/gallery-real/` and `docs/benchmarks.md` actually is.
* Documented requirements: ~8 GB VRAM, ~5 s per image on an H100.
* **The bundled human parser is gone from our path.** Its model card
  (https://huggingface.co/fashn-ai/fashn-human-parser) declares
  `license: other`, `license_name: nvidia-segformer`, and its own LICENSE file
  says the model "inherits the NVIDIA Source Code License for SegFormer". The
  FASHN pipeline imports it at module import and instantiates it in its
  constructor, so the default path used to load NVIDIA-inherited weights whether
  or not masking was on.
  `src/tryon_studio/engines/own_parser.py` replaces it: the engine installs a
  module of the same name in `sys.modules` before `fashn_vton` is imported, so
  the pipeline's `from fashn_human_parser import ...` resolves to our own code,
  and the parser object it builds is our own background/foreground segmenter.
  No NVIDIA weights are downloaded, loaded or required, and the parser package
  does not need to be installed. Two tests hold this: one replaces an installed
  package with the shim, one proves the engine installs the shim before it
  imports `fashn_vton`.
  Still open, and stated as open: the FASHN VTON weights themselves are
  Apache-2.0, but a rendered image is also the product of its training data, and
  nothing here is legal advice. Get a lawyer's read before a commercial launch.

## Engines we deliberately did not ship

| Model | Licence | Why not |
| --- | --- | --- |
| IDM-VTON | CC BY-NC-SA 4.0 | non-commercial |
| CatVTON | CC BY-NC-SA 4.0 | non-commercial |
| OOTDiffusion | CC BY-NC-SA 4.0 | non-commercial |
| StableVITON | CC BY-NC-SA 4.0 | non-commercial |
| Leffa | MIT code, research-only training data | grey area |
| Qwen-Image-Edit + try-on LoRA | Apache-2.0 | ~20B parameters, needs 40 GB+ VRAM |

Source for the survey: https://fashiolabs.com/blog/open-source-virtual-try-on-compared
(checked 6 October 2026).

## Data

The example images in `examples/` were generated for this repository. No real
person appears in them, so there is no consent question. Any photo you add to
the demo must be your own, generated, licensed, or accompanied by written
consent.
