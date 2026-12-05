# Licences: what is safe to ship

Checked December 2026. Not legal advice.

## This project

Apache-2.0.

## The quality engine: FASHN VTON v1.5

* Weights and code: Apache-2.0, commercial use permitted.
  https://huggingface.co/fashn-ai/fashn-vton-1.5
  https://github.com/fashn-AI/fashn-vton-1.5
* Model: 972M-parameter MMDiT, pixel space, 576x864 output, mask-free by default.
* Documented requirements: ~8 GB VRAM, ~5 s per image on an H100.
* **Caveat:** the bundled human parser is a SegFormer-B4 derivative and its
  model card says it inherits the NVIDIA Source Code License. That licence is not
  a clean commercial licence. Mask-free inference reduces the dependency, but the
  parser is still initialised by the pipeline. Before selling this as a service,
  remove or replace it, and say so in the product's terms.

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
