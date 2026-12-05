# tryon-studio

Virtual try-on that runs on open weights only. Give it a photo of a person and a
photo of a garment, and it returns the person wearing that garment.

No hosted AI API, no paid endpoint: every pixel comes from code in this repo or
from an open-weight checkpoint you download yourself.

![composite baseline result](examples/composite_result_tops.png)

*Above: the CPU baseline engine on two AI-generated test images (no real person).
It is a geometric composite, and it looks like one. That is the honest state of
the free path; the photoreal engine is the one below.*

## Status

| Part | State | Notes |
| --- | --- | --- |
| `composite` engine (CPU) | working, tested | ~0.5 s per image on one core. Geometric warp + blend. Visibly a composite. |
| `fashn` engine (FASHN VTON v1.5) | implemented, not yet run here | Needs ~8 GB VRAM. Code path written and wired; waiting for GPU access. |
| Agent loop (analyse, plan, act, verify, retry) | working, tested | Deterministic controller, no LLM, no network. |
| CLI | working, tested | `tryon-studio --person ... --garment ... --consent` |
| HTTP API | working, tested | 3 tests through FastAPI's TestClient: health, a real try-on, and a 400 without consent |
| Web UI | not built yet | Next milestone. |
| CPU timing of the FASHN engine | not measured yet | Will be measured in CI and published here. |

## Why two engines

A photoreal try-on model is a diffusion transformer with roughly a billion
parameters. It needs a GPU: FASHN VTON v1.5 documents about 8 GB of VRAM and
about 5 seconds on an H100. On a CPU it still runs, but slowly enough that it
cannot back a live demo.

So the project has one interface and two implementations:

* `composite` - always available, fast, honest about being a composite. This is
  what the free CPU demo shows.
* `fashn` - the quality path. Same request object, same verification, same
  output contract; it just needs the optional `[fashn]` extra, the weights and a
  GPU.

## Install

```bash
git clone https://github.com/MOHAMEDMETAWEA/tryon-studio
cd tryon-studio
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # CPU baseline + tests
pip install -e ".[dev,fashn]"    # add the quality engine (pulls torch)
```

For the quality engine, download the weights once:

```bash
python scripts/download_weights.py --weights-dir weights
```

## Use

```bash
tryon-studio \
  --person examples/person_generated.png \
  --garment examples/garment_flatlay_generated.png \
  --category tops \
  --consent \
  --out outputs/
```

`--consent` is not a formality: the code refuses to run without it. Use your own
photo, a generated person, or a licensed image. Never a photo of someone who has
not agreed.

Pick the quality engine explicitly when a GPU is present:

```bash
tryon-studio ... --engine fashn --steps 30
```

List what this machine can run:

```bash
tryon-studio --list-engines
```

## How it works

```
person + garment
      |
      v
analyse      face detection, garment cut-out, category guess        (ms, CPU)
      |
      v
plan         pick an engine this machine can actually run
      |
      v
act          engine.run(request)  ->  image(s)
      |        composite: warp + blend + colour match + face paste-back
      |        fashn:     FASHN VTON v1.5 diffusion transformer
      v
verify       size preserved, garment landed, not blurred, face intact
      |
      v
retry        different seed, up to N attempts, then report honestly
```

The verification step is the part that keeps the demo honest. It does not judge
beauty; it catches the failure modes that matter: an engine that returned the
input unchanged, an output that lost the face, a blank image. If nothing passes,
the CLI says so and exits non-zero instead of shipping a broken picture.

## Tests

```bash
pytest -q
```

23 tests, no network, no model weights, no real people: fixtures are drawn with
Pillow. They cover the input rules, the cut-out, both engines' availability
reporting, the verification checks, the agent report and the CLI.

## Licence, and what you may sell

* This repository: Apache-2.0.
* FASHN VTON v1.5 weights and code: Apache-2.0, commercial use allowed
  (https://huggingface.co/fashn-ai/fashn-vton-1.5).
* Caveat that matters commercially: FASHN's bundled human parser inherits the
  NVIDIA SegFormer source licence, which is not a clean commercial licence. The
  model runs mask-free by default; before selling this as a service, the parser
  dependency has to be removed or replaced with a permissively licensed
  segmentation model. That work is on the roadmap, not done.
* For contrast: IDM-VTON, CatVTON, OOTDiffusion and StableVITON are all
  CC BY-NC-SA (non-commercial). They are reference material here, not a
  shippable engine.

More detail in [docs/licences.md](docs/licences.md).

## Limits, stated plainly

* The CPU baseline stretches a garment cut-out onto a torso estimate. Sleeves,
  collars and fabric folds are not modelled. It is a demo of the plumbing.
* The baseline assumes a clean, plain background for the garment photo.
* The quality engine outputs 576x864 pixels. Good for social and catalogue
  previews, not for print.
* Body shape and garment fit are approximated by the model, not measured.
* No video yet.

## Roadmap

1. Measure the FASHN engine on CPU and GPU; publish a real benchmark table.
2. Replace the bundled parser with a permissively licensed segmentation model.
3. Web UI (Gradio or small React app) with a job queue, because a GPU job is not
   an HTTP request that should block.
4. Free GPU deployment (Hugging Face ZeroGPU Space) once the account qualifies.
5. Outfits (top and bottom in one pass), pose control, then video.
