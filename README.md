# tryon-studio

Virtual try-on that runs on open weights only. Give it a photo of a person and a
photo of a garment, and it returns the person wearing that garment.

No hosted AI API, no paid endpoint: every pixel comes from code in this repo or
from an open-weight checkpoint you download yourself.

**Live demo: <https://tryon-studio-q9g3.onrender.com>** - a free instance, so it
sleeps when idle: the first request of the day can take most of a minute to wake
it. Once awake, the interactive box defaults to IDM-VTON, the quality engine, and
a try-on there takes 30 to 60 seconds of engine time, queue included; the measured
renders on the page came back in 28.9 to 40.3 s. The CPU composite is the fallback
button under it, and the result says which engine made it.

The renders in the gallery below were made by FASHN VTON v1.5 on a GPU runner. Its
weights are not installed on the deployed free instance - `/engines` reports
`fashn-vton is not importable` - so those images are a stored record of that
engine, not something the live instance can reproduce today.

![composite baseline result](examples/composite_result_tops.png)

*Above: the CPU baseline engine on two AI-generated test images (no real person).
It is a geometric composite, and it looks like one. That is the honest state of
the free path; the photoreal engine is the one below.*

## A real result

The quality engine, running on a CPU runner with open weights, from
`examples/person_generated.png` and `examples/garment_flatlay_generated.png`:

![a generated person wearing the navy tee](docs/benchmark-images/fashn-t-shirt.png)

He is wearing the tee: the garment follows the torso, the sleeves end where short
sleeves end, the neckline sits on the collarbone, and the face, hands, background
and lighting carry through. 752.6 seconds on 4 vCPU at 8 sampling steps, output
576x768. More pairs, and the criteria it passes and fails, in
[docs/benchmarks.md](docs/benchmarks.md) and
[docs/evaluation-fashn.md](docs/evaluation-fashn.md).

The same pair through the CPU baseline, for contrast - this is what a paste looks
like, and why the baseline is labelled a baseline:

![the same pair through the CPU baseline](docs/benchmark-images/composite-t-shirt.png)

## What is ours and what is not

This repository does not contain a trained model, and nothing here calls a hosted
AI API at runtime. Say it plainly, because it is the first thing a reader will
wonder.

**Not ours**

* The try-on model: FASHN VTON v1.5, a 972M-parameter diffusion transformer
  trained by FASHN AI and released under Apache-2.0. We download the published
  weights. We did not train, fine-tune or modify them.
* Pose detection: the DWPose ONNX models (Apache-2.0), published by the DWPose
  authors and fetched from `fashn-ai/DWPose`.
* Human parsing: FASHN's SegFormer-based parser, which carries its own licence
  (see `docs/licences.md`).
* The CPU baseline uses no learned weights at all. It is OpenCV geometry.

**Ours**

* The engine abstraction, and the whole `composite` engine: garment cut-out,
  face-anchored torso estimate, perspective warp, feathered blend, LAB colour
  matching, face paste-back.
* The agent loop: analyse, plan, act, verify, retry, report, with a structured
  JSON report you can diff and log.
* The verification layer and its thresholds, the CLI, the FastAPI service, the
  test suite, the CI pipeline and these docs.

**Network, exactly**

* Runtime makes zero outbound network calls once the weights are cached.
* The one network step is `scripts/download_weights.py`. It fetches
  `model.safetensors`, the two DWPose ONNX files, and caches the human parser
  weights. Run it once; it prints every file it fetched.
* `tests/test_offline.py` blocks sockets at the process level and runs the whole
  agent loop, so the claim is tested, not asserted, for the CPU path. For the
  quality engine the same claim rests on reading FASHN's code (local files plus
  the populated Hugging Face cache) until the engine has been run offline once.

In one line: the intelligence is a pretrained open-weight model; the engineering
around it is ours.

## Status

| Part | State | Notes |
| --- | --- | --- |
| `composite` engine (CPU) | working, tested | ~0.5 s per image on one core. Geometric warp + blend. Visibly a composite. |
| `fashn` engine (FASHN VTON v1.5) | runs, measured on CPU | 4.7 min per image on a 4 vCPU / 16 GB GitHub runner at 8 steps, 7.1 GB peak. Output is 576x864. |
| Agent loop (analyse, plan, act, verify, retry) | working, tested | Deterministic controller, no LLM, no network. |
| CLI | working, tested | `tryon-studio --person ... --garment ... --consent` |
| HTTP API | working, tested | 3 tests through FastAPI's TestClient: health, a real try-on, and a 400 without consent |
| Web UI | working, deployed | https://tryon-studio-q9g3.onrender.com - the real renders first, then the live try-on. Free instance: 0.1 CPU, so a try-on there takes 15-20 s. |
| Live camera mode | not built | The owner's second mode. A free T4 needs 13-16 s per sampling step, so a live feed is a compute question before it is a code question. |
| Full outfit in one pass | not built | One garment per request today. The engine has no multi-garment path. |
| Caps, scarves, shoes, bags | not built | The pipeline's slots are tops, bottoms and one-pieces. |
| CPU timing of the FASHN engine | measured | 14m14s for three images (4.7 min each, 197% CPU, 7.1 GB peak RSS) on a GitHub-hosted 4 vCPU runner. |
| Evaluation sheet against brand criteria | working | `docs/evaluation-*.md`, generated by `scripts/evaluate.py` from the benchmark outputs. |
| Retail landscape research | done | `docs/retail-tryon.md`: how Zara, ASOS, Google, Walmart and H&M actually do it, from their own sources. |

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

### Two requirements that decide what you get

**OpenCV has to include the objdetect module.** The face-preservation check uses
`cv2.CascadeClassifier`. OpenCV 5.x headless builds drop it: on that build
`detect_faces` returns an empty list for every image, so the face check cannot
run. It reports **unverified** with the reason rather than a pass, and
`python scripts/local_run.py doctor` prints the OpenCV version and
`face check unavailable (results report unverified)`. This was measured, not
assumed: the free Colab GPU environment installs opencv **5.1.0**, where
`hasattr(cv2, "CascadeClassifier")` is `False`, and every render from that session
came back unverified. Pin a build that has it:

```bash
pip install "opencv-python-headless<5"
```

**The CPU baseline needs a garment it can separate from its background.** It
finds the garment by colour difference from the photo's border. A white shirt on
a white or pale background has no edge to find: the cut-out covered 4% of the
garment box on one of the six example photos. The engine now **refuses** with
that number instead of returning the person unchanged - an engine that returns
its input and calls it a result is a silent failure, not a fallback. Use a
garment photo on a contrasting background, or the quality engine.

### Run it on a free Colab T4

Open `notebooks/colab-tryon.ipynb` in Colab (File > Open notebook > GitHub, paste
the repo URL), set Runtime > Change runtime type > T4 GPU, then Run all. It
installs, downloads the weights, renders the six benchmark pairs at full steps
with per-image timing, and copies the results to your Drive.

### Run the quality path anywhere

`docs/quality-path-runbook.md` has the exact commands and the measured seconds for
every machine this engine has run on (4 vCPU CPU, free Colab T4, a ZeroGPU A10G),
each with the log file its number came from. If a machine is not in that table, it
has not been measured there.

`space/` is a ready Gradio package for the same engine on a ZeroGPU Space, with
`docs/space-deploy.md` as the publishing checklist. It is written and not yet
published: a ZeroGPU Space needs an account eligible for that hardware.

### Run the web demo

```bash
pip install -r requirements-demo.txt && pip install --no-deps -e .
uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000   # http://localhost:8000
```

`render.yaml` is the same service on Render's free tier: no GPU, no card, no paid
plan. The page greys out any engine the machine cannot run and says why.

## Waiting for a GPU

Everything that needs real GPU time - the six pairs at 20 steps, the latency
numbers, printed garments, body variety, the categories we have never rendered -
is listed with its exact command and expected duration in
[`docs/waiting-for-the-laptop.md`](docs/waiting-for-the-laptop.md). It is a
parked backlog, not a plan that depends on free capacity.

## Known limitations

Measured, not guessed. Each of these is a number in `docs/benchmarks.md`.

* **Bottoms used to be unmeasurable; the metric now measures the garment.** The
  old 117-118 delta E for trousers was the mask, not the model: the changed region
  covered 41% of the torso box, so it swallowed the unchanged tee and the
  background. Two masks replace it (`garment_colour_mask`, `garment_region_mask`),
  and over the leg region the committed trousers render sits **2.1 delta E** from
  the garment. The fit is still the weak part: loose, and the waistband merges
  into the tee hem.
* **Dresses are partial.** The silhouette lands (torso coverage 0.60) but it is
  not a full garment: over the changed region the committed render reads 2.6
  delta E, over garment pixels **1.1**. The 38-48 figures in the older table came
  from the mixture mask and are superseded.
* **Product-page resolution is not there.** Native output is 576x768; a product
  page needs 1500+ on the short side. Super-resolution was tested and rejected:
  on a reference test both open models land further from the truth than a plain
  bicubic resize and add 1.6-7.6x the truth's high-frequency energy (halos, not
  fabric). The numbers and the crops are in `docs/superres.md`.
* **Identity is not verified by a learned metric.** The face check is a detector
  count, and it reports unverified when the OpenCV build has no cascade (see
  Install).
* **Live camera is not live.** A labelled preview plus a real quality frame
  arriving seconds later; no diffusion model runs at frame rate.
* **One garment per request.** Full outfits need a multi-garment path that does
  not exist yet.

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

65 tests, no network, no model weights, no real people: fixtures are drawn with
Pillow. They cover the input rules, the cut-out, both engines' availability
reporting, the verification checks, the metrics, the colour correction, the refine
gate, the fit estimate, the agent's candidate ranking, the benchmark sweep's
append behaviour and argument rules, and the CLI.

## Licence, and what you may sell

* This repository: Apache-2.0.
* FASHN VTON v1.5 weights and code: Apache-2.0 on the model page
  (https://huggingface.co/fashn-ai/fashn-vton-1.5). Corrected 7 Dec 2026: the
  words "commercial use allowed" were not established for the whole pipeline.
  FASHN's own parser inherits NVIDIA's SegFormer licence, whose section 3.3 says
  the Work "only may be used or intended for use non-commercially" (research or
  evaluation only). This repository replaces that parser with its own, but the
  gallery renders on the page were made on FASHN's hosted Space, which I could not
  inspect. Treat commercial use as unconfirmed and get a legal read before any brand.
* FASHN's bundled human parser is a SegFormer derivative under the NVIDIA Source
  Code License, and the upstream pipeline loads it on construction. This
  repository no longer uses it: `src/tryon_studio/engines/own_parser.py` supplies
  our own segmenter in its place, and the engine installs it before `fashn_vton`
  is imported, so the parser package need not even be installed and no NVIDIA
  weights are downloaded. Two tests hold that. The licence files are in
  `docs/licences.md`.
* For contrast: IDM-VTON, CatVTON, OOTDiffusion and StableVITON are all
  CC BY-NC-SA (non-commercial). They are reference material here, not a
  shippable engine.

More detail in [docs/licences.md](docs/licences.md).

## Limits, stated plainly

* The CPU baseline stretches a garment cut-out onto a torso estimate. Sleeves,
  collars and fabric folds are not modelled. It is a demo of the plumbing.
* The baseline assumes a clean, plain background for the garment photo.
* The quality engine outputs 576x768 pixels at the settings measured here: below
  the resolution a product page needs. Its native output is fixed by the model.
* Fabric texture survives on cotton and denim at that size and is lost on wool.
  Colour drifts on white, black and camel garments.
* No real person's photo has been tested yet. Every image in this repository is
  AI-generated, and the first real photo will be the owner's own, with his
  consent recorded before the run.
* Body shape and garment fit are approximated by the model, not measured.
* No video yet.

## Where the scope stands

[docs/scope-checklist.md](docs/scope-checklist.md) lists every item agreed for this
project with its real state: verified, partial, open, or blocked on a GPU. It is
kept current rather than rewritten to look finished.

## Plan

The direction, stated so it can be judged:

**Realism first, speed last.** The result has to look like the person is wearing
the garment. Processing time is shown honestly on the page; it is not a
constraint until the realism is there.

**Compute ladder: free and local only.** The free shared GPU queue for renders
(FASHN v1.5, 30 steps, timed), and the owner's own machine for anything that
needs to run on demand. Rented compute is not part of this project: the owner
has ruled out spending, so no plan here depends on it and none asks for it.

**Every garment type, not upper body only.** Tops, shirts, jackets, trousers,
dresses, caps, and full outfits as a later stage, across men, women, children,
ages and body sizes, with the combinations that break shown rather than hidden.

**Where the realism is lost gets measured before anything is swapped.** FASHN
VTON v1.5 is benchmarked against Leffa on the same pairs, by numbers and by eye,
before any model change. Leffa's own code and checkpoint card are MIT, but its
checkpoints are built on a Stable Diffusion base (OpenRAIL) and its README credits
IDM-VTON and CatVTON code, both non-commercial, so its base-model terms need
reading before any use. Novelty is not a reason to switch.

**No blind face swap or face paste.** Identity is preserved through conditioning
and then verified, never by pasting a face back on.

**Super resolution only when it invents nothing.** No added texture, no altered
logos or text, reference-guided and detail-preserving, and the QA gate rejects any
upscale whose OCR or garment similarity drops.

**Garment fidelity is the core work:** garment understanding, stronger reference
conditioning, local detail restoration at logos, pockets and zips, and garment
similarity verification restricted to the garment region.

**Evaluation is a set, not a number.** Face similarity, garment similarity, colour
delta E, LPIPS, SSIM, texture retention, OCR, and a small human A/B. No single
metric is treated as proof of realism.

**Fit is advisory, always.** Size and fit cannot be exact from a single photo, so
it is presented as an estimate with an error margin and never as exact sizing.

**3D and cloth simulation is a later research track, not this stage.**

Concretely, in order:

1. T4 at 30 steps: per-image time, VRAM, and the metrics on 8-step versus 30-step
   renders, so the effect of sampling is measured rather than assumed.
2. Replace the bundled human parser: it inherits NVIDIA's SegFormer licence, which
   is not commercial-clean, and it is in the default path.
3. The metric gate wired to the retry loop, calibrated on renders judged good.
4. Colour correction inside the garment region, measured by delta E before and after.
5. The ablation table: baseline, plus gate, plus colour, plus resolution.
6. The hard-case set: crossed arms, long hair, busy patterns, colours near skin
   tone, side poses.
7. The near-live camera: a frame every few seconds with the delay on screen, real
   per-frame numbers in the README, never called real-time.
8. Outfits (top and bottom in one pass), pose control, then video.
the free path; the photoreal engine is the one below.*

## A real result

The quality engine, running on a CPU runner with open weights, from
`examples/person_generated.png` and `examples/garment_flatlay_generated.png`:

![a generated person wearing the navy tee](docs/benchmark-images/fashn-t-shirt.png)

He is wearing the tee: the garment follows the torso, the sleeves end where short
sleeves end, the neckline sits on the collarbone, and the face, hands, background
and lighting carry through. 752.6 seconds on 4 vCPU at 8 sampling steps, output
576x768. More pairs, and the criteria it passes and fails, in
[docs/benchmarks.md](docs/benchmarks.md) and
[docs/evaluation-fashn.md](docs/evaluation-fashn.md).

The same pair through the CPU baseline, for contrast - this is what a paste looks
like, and why the baseline is labelled a baseline:

![the same pair through the CPU baseline](docs/benchmark-images/composite-t-shirt.png)

## What is ours and what is not

This repository does not contain a trained model, and nothing here calls a hosted
AI API at runtime. Say it plainly, because it is the first thing a reader will
wonder.

**Not ours**

* The try-on model: FASHN VTON v1.5, a 972M-parameter diffusion transformer
  trained by FASHN AI and released under Apache-2.0. We download the published
  weights. We did not train, fine-tune or modify them.
* Pose detection: the DWPose ONNX models (Apache-2.0), published by the DWPose
  authors and fetched from `fashn-ai/DWPose`.
* Human parsing: FASHN's SegFormer-based parser, which carries its own licence
  (see `docs/licences.md`).
* The CPU baseline uses no learned weights at all. It is OpenCV geometry.

**Ours**

* The engine abstraction, and the whole `composite` engine: garment cut-out,
  face-anchored torso estimate, perspective warp, feathered blend, LAB colour
  matching, face paste-back.
* The agent loop: analyse, plan, act, verify, retry, report, with a structured
  JSON report you can diff and log.
* The verification layer and its thresholds, the CLI, the FastAPI service, the
  test suite, the CI pipeline and these docs.

**Network, exactly**

* Runtime makes zero outbound network calls once the weights are cached.
* The one network step is `scripts/download_weights.py`. It fetches
  `model.safetensors`, the two DWPose ONNX files, and caches the human parser
  weights. Run it once; it prints every file it fetched.
* `tests/test_offline.py` blocks sockets at the process level and runs the whole
  agent loop, so the claim is tested, not asserted, for the CPU path. For the
  quality engine the same claim rests on reading FASHN's code (local files plus
  the populated Hugging Face cache) until the engine has been run offline once.

In one line: the intelligence is a pretrained open-weight model; the engineering
around it is ours.

## Status

| Part | State | Notes |
| --- | --- | --- |
| `composite` engine (CPU) | working, tested | ~0.5 s per image on one core. Geometric warp + blend. Visibly a composite. |
| `fashn` engine (FASHN VTON v1.5) | runs, measured on CPU | 4.7 min per image on a 4 vCPU / 16 GB GitHub runner at 8 steps, 7.1 GB peak. Output is 576x864. |
| Agent loop (analyse, plan, act, verify, retry) | working, tested | Deterministic controller, no LLM, no network. |
| CLI | working, tested | `tryon-studio --person ... --garment ... --consent` |
| HTTP API | working, tested | 3 tests through FastAPI's TestClient: health, a real try-on, and a 400 without consent |
| Web UI | working, deployed | https://tryon-studio-q9g3.onrender.com - the real renders first, then the live try-on. Free instance: 0.1 CPU, so a try-on there takes 15-20 s. |
| Live camera mode | not built | The owner's second mode. A free T4 needs 13-16 s per sampling step, so a live feed is a compute question before it is a code question. |
| Full outfit in one pass | not built | One garment per request today. The engine has no multi-garment path. |
| Caps, scarves, shoes, bags | not built | The pipeline's slots are tops, bottoms and one-pieces. |
| CPU timing of the FASHN engine | measured | 14m14s for three images (4.7 min each, 197% CPU, 7.1 GB peak RSS) on a GitHub-hosted 4 vCPU runner. |
| Evaluation sheet against brand criteria | working | `docs/evaluation-*.md`, generated by `scripts/evaluate.py` from the benchmark outputs. |
| Retail landscape research | done | `docs/retail-tryon.md`: how Zara, ASOS, Google, Walmart and H&M actually do it, from their own sources. |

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

### Two requirements that decide what you get

**OpenCV has to include the objdetect module.** The face-preservation check uses
`cv2.CascadeClassifier`. OpenCV 5.x headless builds drop it: on that build
`detect_faces` returns an empty list for every image, so the face check cannot
run. It reports **unverified** with the reason rather than a pass, and
`python scripts/local_run.py doctor` prints the OpenCV version and
`face check unavailable (results report unverified)`. This was measured, not
assumed: the free Colab GPU environment installs opencv **5.1.0**, where
`hasattr(cv2, "CascadeClassifier")` is `False`, and every render from that session
came back unverified. Pin a build that has it:

```bash
pip install "opencv-python-headless<5"
```

**The CPU baseline needs a garment it can separate from its background.** It
finds the garment by colour difference from the photo's border. A white shirt on
a white or pale background has no edge to find: the cut-out covered 4% of the
garment box on one of the six example photos. The engine now **refuses** with
that number instead of returning the person unchanged - an engine that returns
its input and calls it a result is a silent failure, not a fallback. Use a
garment photo on a contrasting background, or the quality engine.

### Run it on a free Colab T4

Open `notebooks/colab-tryon.ipynb` in Colab (File > Open notebook > GitHub, paste
the repo URL), set Runtime > Change runtime type > T4 GPU, then Run all. It
installs, downloads the weights, renders the six benchmark pairs at full steps
with per-image timing, and copies the results to your Drive.

### Run the quality path anywhere

`docs/quality-path-runbook.md` has the exact commands and the measured seconds for
every machine this engine has run on (4 vCPU CPU, free Colab T4, a ZeroGPU A10G),
each with the log file its number came from. If a machine is not in that table, it
has not been measured there.

`space/` is a ready Gradio package for the same engine on a ZeroGPU Space, with
`docs/space-deploy.md` as the publishing checklist. It is written and not yet
published: a ZeroGPU Space needs an account eligible for that hardware.

### Run the web demo

```bash
pip install -r requirements-demo.txt && pip install --no-deps -e .
uvicorn tryon_studio.api:app --host 0.0.0.0 --port 8000   # http://localhost:8000
```

`render.yaml` is the same service on Render's free tier: no GPU, no card, no paid
plan. The page greys out any engine the machine cannot run and says why.

## Waiting for a GPU

Everything that needs real GPU time - the six pairs at 20 steps, the latency
numbers, printed garments, body variety, the categories we have never rendered -
is listed with its exact command and expected duration in
[`docs/waiting-for-the-laptop.md`](docs/waiting-for-the-laptop.md). It is a
parked backlog, not a plan that depends on free capacity.

## Known limitations

Measured, not guessed. Each of these is a number in `docs/benchmarks.md`.

* **Bottoms used to be unmeasurable; the metric now measures the garment.** The
  old 117-118 delta E for trousers was the mask, not the model: the changed region
  covered 41% of the torso box, so it swallowed the unchanged tee and the
  background. Two masks replace it (`garment_colour_mask`, `garment_region_mask`),
  and over the leg region the committed trousers render sits **2.1 delta E** from
  the garment. The fit is still the weak part: loose, and the waistband merges
  into the tee hem.
* **Dresses are partial.** The silhouette lands (torso coverage 0.60) but it is
  not a full garment: over the changed region the committed render reads 2.6
  delta E, over garment pixels **1.1**. The 38-48 figures in the older table came
  from the mixture mask and are superseded.
* **Product-page resolution is not there.** Native output is 576x768; a product
  page needs 1500+ on the short side. Super-resolution was tested and rejected:
  on a reference test both open models land further from the truth than a plain
  bicubic resize and add 1.6-7.6x the truth's high-frequency energy (halos, not
  fabric). The numbers and the crops are in `docs/superres.md`.
* **Identity is not verified by a learned metric.** The face check is a detector
  count, and it reports unverified when the OpenCV build has no cascade (see
  Install).
* **Live camera is not live.** A labelled preview plus a real quality frame
  arriving seconds later; no diffusion model runs at frame rate.
* **One garment per request.** Full outfits need a multi-garment path that does
  not exist yet.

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

65 tests, no network, no model weights, no real people: fixtures are drawn with
Pillow. They cover the input rules, the cut-out, both engines' availability
reporting, the verification checks, the metrics, the colour correction, the refine
gate, the fit estimate, the agent's candidate ranking, the benchmark sweep's
append behaviour and argument rules, and the CLI.

## Licence, and what you may sell

* This repository: Apache-2.0.
* FASHN VTON v1.5 weights and code: Apache-2.0 on the model page
  (https://huggingface.co/fashn-ai/fashn-vton-1.5). Corrected 7 Dec 2026: the
  words "commercial use allowed" were not established for the whole pipeline.
  FASHN's own parser inherits NVIDIA's SegFormer licence, whose section 3.3 says
  the Work "only may be used or intended for use non-commercially" (research or
  evaluation only). This repository replaces that parser with its own, but the
  gallery renders on the page were made on FASHN's hosted Space, which I could not
  inspect. Treat commercial use as unconfirmed and get a legal read before any brand.
* FASHN's bundled human parser is a SegFormer derivative under the NVIDIA Source
  Code License, and the upstream pipeline loads it on construction. This
  repository no longer uses it: `src/tryon_studio/engines/own_parser.py` supplies
  our own segmenter in its place, and the engine installs it before `fashn_vton`
  is imported, so the parser package need not even be installed and no NVIDIA
  weights are downloaded. Two tests hold that. The licence files are in
  `docs/licences.md`.
* For contrast: IDM-VTON, CatVTON, OOTDiffusion and StableVITON are all
  CC BY-NC-SA (non-commercial). They are reference material here, not a
  shippable engine.

More detail in [docs/licences.md](docs/licences.md).

## Limits, stated plainly

* The CPU baseline stretches a garment cut-out onto a torso estimate. Sleeves,
  collars and fabric folds are not modelled. It is a demo of the plumbing.
* The baseline assumes a clean, plain background for the garment photo.
* The quality engine outputs 576x768 pixels at the settings measured here: below
  the resolution a product page needs. Its native output is fixed by the model.
* Fabric texture survives on cotton and denim at that size and is lost on wool.
  Colour drifts on white, black and camel garments.
* No real person's photo has been tested yet. Every image in this repository is
  AI-generated, and the first real photo will be the owner's own, with his
  consent recorded before the run.
* Body shape and garment fit are approximated by the model, not measured.
* No video yet.

## Where the scope stands

[docs/scope-checklist.md](docs/scope-checklist.md) lists every item agreed for this
project with its real state: verified, partial, open, or blocked on a GPU. It is
kept current rather than rewritten to look finished.

## Plan

The direction, stated so it can be judged:

**Realism first, speed last.** The result has to look like the person is wearing
the garment. Processing time is shown honestly on the page; it is not a
constraint until the realism is there.

**Compute ladder: free and local only.** The free shared GPU queue for renders
(FASHN v1.5, 30 steps, timed), and the owner's own machine for anything that
needs to run on demand. Rented compute is not part of this project: the owner
has ruled out spending, so no plan here depends on it and none asks for it.

**Every garment type, not upper body only.** Tops, shirts, jackets, trousers,
dresses, caps, and full outfits as a later stage, across men, women, children,
ages and body sizes, with the combinations that break shown rather than hidden.

**Where the realism is lost gets measured before anything is swapped.** FASHN
VTON v1.5 is benchmarked against Leffa on the same pairs, by numbers and by eye,
before any model change. Leffa's own code and checkpoint card are MIT, but its
checkpoints are built on a Stable Diffusion base (OpenRAIL) and its README credits
IDM-VTON and CatVTON code, both non-commercial, so its base-model terms need
reading before any use. Novelty is not a reason to switch.

**No blind face swap or face paste.** Identity is preserved through conditioning
and then verified, never by pasting a face back on.

**Super resolution only when it invents nothing.** No added texture, no altered
logos or text, reference-guided and detail-preserving, and the QA gate rejects any
upscale whose OCR or garment similarity drops.

**Garment fidelity is the core work:** garment understanding, stronger reference
conditioning, local detail restoration at logos, pockets and zips, and garment
similarity verification restricted to the garment region.

**Evaluation is a set, not a number.** Face similarity, garment similarity, colour
delta E, LPIPS, SSIM, texture retention, OCR, and a small human A/B. No single
metric is treated as proof of realism.

**Fit is advisory, always.** Size and fit cannot be exact from a single photo, so
it is presented as an estimate with an error margin and never as exact sizing.

**3D and cloth simulation is a later research track, not this stage.**

Concretely, in order:

1. T4 at 30 steps: per-image time, VRAM, and the metrics on 8-step versus 30-step
   renders, so the effect of sampling is measured rather than assumed.
2. Replace the bundled human parser: it inherits NVIDIA's SegFormer licence, which
   is not commercial-clean, and it is in the default path.
3. The metric gate wired to the retry loop, calibrated on renders judged good.
4. Colour correction inside the garment region, measured by delta E before and after.
5. The ablation table: baseline, plus gate, plus colour, plus resolution.
6. The hard-case set: crossed arms, long hair, busy patterns, colours near skin
   tone, side poses.
7. The near-live camera: a frame every few seconds with the delay on screen, real
   per-frame numbers in the README, never called real-time.
8. Outfits (top and bottom in one pass), pose control, then video.
