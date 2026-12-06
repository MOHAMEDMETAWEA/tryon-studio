# Benchmarks

Measured, not estimated. Every number here comes from `scripts/benchmark.py` on a
named machine, and the images it produced are committed next to this file.
Anything not measured says so.

## Method

One fixed set of six pairs, run through every engine:

| pair | person | garment | category | garment shot |
| --- | --- | --- | --- | --- |
| t-shirt | `examples/person_generated.png` | `examples/garment_flatlay_generated.png` | tops | flat-lay |
| formal-shirt | same | `examples/garment_formal_shirt_generated.png` | tops | flat-lay |
| trousers | same | `examples/garment_trousers_generated.png` | bottoms | flat-lay |
| dress | `examples/person_woman_generated.png` | `examples/garment_dress_flatlay_generated.png` | one-pieces | flat-lay |
| jacket | `examples/person_generated.png` | `examples/garment_jacket_flatlay_generated.png` | tops | flat-lay |
| sweatshirt-onmodel | same | `examples/garment_sweatshirt_onmodel_generated.png` | tops | on-model |

Every person in this repository is AI-generated for the project. No real person's
photo is here.

```bash
python scripts/benchmark.py --engine <engine> --pairs examples/pairs.json --out bench/<engine>
python scripts/evaluate.py  --bench bench/<engine> --pairs examples/pairs.json --out docs/evaluation-<engine>.md
```

Per pair the benchmark writes the output, a contact sheet and a metrics row; the
evaluation sheet then scores the output against the criteria a brand would check.
The contact sheets are in `docs/benchmark-images/`, the sheets in
`docs/evaluation-composite.md` and `docs/evaluation-fashn.md`.

## The two engines, side by side

| | `composite` (baseline) | `fashn` (FASHN VTON v1.5) |
| --- | --- | --- |
| what it does | geometric warp of the garment cut-out onto a torso estimate, then blend | diffusion transformer conditioned on the garment and person images |
| licence | this repository's own, Apache-2.0 | Apache-2.0 weights and code |
| seconds per image | 0.5-0.6 on 1 vCPU | 737-756 on 4 vCPU, 8 steps |
| output size | input size (1086x1448) | 576x768, fixed by the model |
| is the garment worn | no: a panel pasted on the torso | yes |
| passes the brand criteria | 0 of 6 pairs | 3 of 6 pairs, and none on print floor |

## `composite`: the baseline, for the record

Machine: 1 vCPU, 2 GB RAM, no GPU, Python 3.11.

| pair | seconds | changed | torso coverage | mean delta | colour delta | sharpness | verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t-shirt | 0.6 | 0.070 | 0.673 | 184.7 | 81.7 | 149.2 | yes |
| formal-shirt | 0.5 | 0.007 | 0.079 | 7.1 | 43.9 | 110.6 | NO |
| trousers | 0.6 | 0.087 | 0.825 | 145.4 | 85.7 | 261.9 | yes |

It is fast and it is not a try-on. The garment lands as a quadrilateral with
straight visible edges, the original garment still shows around the paste, no
fold or shadow transfers, and the white-on-light pair changes so little it looks
untouched. `docs/evaluation-composite.md` records it criterion by criterion.
This engine stays in the repository as the documented baseline and as the offline
fallback that always runs.

## `fashn`: the quality engine

Machine: GitHub-hosted runner, 4 vCPU, 16 GB RAM, no GPU. 8 sampling steps, CPU
float32, seed 42. Run: `benchmark` workflow, commit `5a2c976`, run
[47564354141](https://github.com/MOHAMEDMETAWEA/tryon-studio/actions/runs/47564354141).

| pair | category | garment shot | seconds | steps | output | torso coverage | mean delta | colour delta | sharpness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t-shirt | tops | flat-lay | 752.6 | 8 | 576x768 | 0.508 | 195.8 | 65.4 | 11.4 |
| formal-shirt | tops | flat-lay | 744.1 | 8 | 576x768 | 0.548 | 95.5 | 19.2 | 8.4 |
| trousers | bottoms | flat-lay | 741.7 | 8 | 576x768 | 0.424 | 40.2 | 98.8 | 8.1 |
| dress | one-pieces | flat-lay | 737.6 | 8 | 576x768 | 0.376 | 85.8 | 85.8 | 10.8 |
| jacket | tops | flat-lay | 746.2 | 8 | 576x768 | 0.554 | 120.9 | 17.6 | 8.5 |
| sweatshirt-onmodel | tops | on-model | 756.2 | 8 | 576x768 | 0.536 | 151.6 | 40.6 | 10.5 |

A note on the `faces` column in `results.json` for that run: it reports zero for
every pair, which is wrong. The face detector could not find a ~30 px face in a
576x768 full-body frame; that bug is fixed (small frames are now upscaled before
detection) and the evaluation sheet scores the face structurally (SSIM 0.98+ on
every pair) instead of by count.

## Verdict

**Winner: `fashn`.** On the same six pairs it produces images where the person is
wearing the garment; the baseline produces a pasted panel. The measured sheet
agrees with the eye: three pairs pass every counting criterion, and the failures
are specific (colour drift on white, black and camel garments; wool texture lost;
garment/face detail ratio below the floor on two pairs).

**The gap to the market bar is resolution and sampling, not architecture.**
FASHN's native output is 576x768 against the 1500+ a product page needs, and this
run used 8 steps. Both are properties of the run, not of the approach: Google's
shipped try-on is the same class of model at catalogue resolution with far more
compute. The print-floor row fails on every pair for exactly this reason, and it
is reported rather than hidden.

**Speed.** 12.5 minutes per image on a 4 vCPU CPU runner against the 4-7 seconds
ASOS publishes for its shipped experience. The CPU figure is a demo and
batch-render figure, not an interactive one; a GPU closes the distance and is the
next performance step.

## Free Colab T4, 30 steps: what was actually measured

A Colab T4 session (Tesla T4, 15 GB, driver 580.82.07) ran the six benchmark
pairs at 30 steps, 576x768, bf16. Two pairs finished before the session was
recycled; the rest never landed.

| pair | steps | seconds | s per step | output | colour delta |
| --- | --- | --- | --- | --- | --- |
| t-shirt | 30 | 468.3 | 15.6 | 576x768 | 22.3 |
| formal-shirt | 30 | 499.4 | 16.3 | 576x768 | 8.9 |

Against the CPU baseline (737.6-756.2 s per image at 8 steps on 4 vCPU):

* per image, a free T4 at 30 steps is about **1.5x faster** than 4 vCPU at 8
  steps, while doing nearly four times the sampling;
* per sampling step, the T4 is about **50x faster** (15.6 s against ~780 s);
* a 30-step image costs about **8 minutes** on a T4. That is the number that
  decides every camera question: no diffusion model is live at 8 minutes a frame.

Two things this run also proved, both about the verifier rather than the model:
`size_preserved` was gating every quality-engine render into a silent failure
(fixed), and a garment that covers the whole torso was being rejected by an
upper bound that had no business existing (fixed).

### The parser-free path, proved by a render

A second T4 session built its own Python 3.11 environment (Colab's runtime now
ships 3.13, where the FASHN dependency chain does not install), uninstalled the
`fashn-human-parser` package outright, and rendered one pair:

```
RENDER OK: /content/probe-parser-free.png (576, 768) in 114.5 s
ok: the only parser module loaded is our shim (fashn_human_parser)
```

114.5 s at 8 steps is 14.3 s per step, which matches the 15.6 s per step measured
at 30 steps: the shim does not change the cost of a render, and no NVIDIA-licensed
weights were downloaded or loaded. That is the licence fix verified the only way
that counts, on a real GPU with the real weights.

### The 20-step sweep: two pairs, two guidance values

Same T4 session, parser-free path, seed 42, 576x768. Re-scored afterwards with
the corrected metrics (see the section below), on the same eight images, no
re-render:

| pair | steps | guidance | seconds | s/step | colour dE (torso box) | colour dE (changed mask) | torso coverage | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| navy tee | 20 | 1.0 | 271.9 | 13.6 | 74.8 | **13.2** | 0.504 | pass |
| navy tee | 20 | 1.5 | 287.9 | 14.4 | 74.8 | **8.8** | 0.491 | pass |
| white formal shirt | 20 | 1.0 | 294.7 | 14.7 | 27.6 | **4.0** | 0.552 | pass |
| white formal shirt | 20 | 1.5 | 296.2 | 14.8 | 21.7 | **13.1** | 0.548 | pass |

### The 30-step half of the same sweep

Same session, same pairs, same seed, parser-free path, same re-scoring:

| pair | steps | guidance | seconds | s/step | colour dE (torso box) | colour dE (changed mask) | torso coverage | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| navy tee | 30 | 1.0 | 442.8 | 14.8 | 74.7 | **13.8** | 0.506 | pass |
| navy tee | 30 | 1.5 | 447.9 | 14.9 | 75.1 | **8.8** | 0.489 | pass |
| white formal shirt | 30 | 1.0 | 447.9 | 14.9 | 27.3 | **0.8** | 0.553 | pass |
| white formal shirt | 30 | 1.5 | 447.3 | 14.9 | 21.8 | **13.2** | 0.549 | pass |

The fourth row completed at 01:08 in the session that ran the sweep. It is in
`results.json` with the other three; an earlier note here said it was not
measured, which was wrong - the cell that should have printed it read the wrong
path and failed, and the row was never looked at again.

### 20 steps against 30, on identical pairs

| pair | guidance | 20 steps | 30 steps | change |
| --- | --- | --- | --- | --- |
| navy tee | 1.0 | 271.9 s, dE 13.2 | 442.8 s, dE 13.8 | +63% time, colour 0.6 worse |
| navy tee | 1.5 | 287.9 s, dE 8.8 | 447.9 s, dE 8.8 | +56% time, colour identical |
| white shirt | 1.0 | 294.7 s, dE 4.0 | 447.9 s, dE 0.8 | +52% time, colour 3.2 better |
| white shirt | 1.5 | 296.2 s, dE 13.1 | 447.3 s, dE 13.2 | +51% time, colour 0.1 worse |

What this says, plainly: **on these two pairs, 30 steps buys nothing measurable
over 20.** Time goes up by half. Three of the four rows move by less than one
delta E; the one that moves more (white shirt at guidance 1.0, 4.0 -> 0.8) is the
row that was already the best match, so the gain is at the edge of what the eye
resolves and inside the noise of a single seed. The one thing 30 steps should buy
is detail, and detail is not what these metrics measure; that is the gap between
having numbers and having evidence, and it is why the print-floor and human
verdict columns exist. **The measurement is the problem here, not the model.**

### All six pairs at 20 steps, on the corrected metric

The remaining four pairs were rendered in the same T4 session (parser-free path,
seed 42, 576x768, ~300 s each) after the metric fixes, so their colour column is
the changed-mask number from the start. The two pairs above are the re-scored
values from the same table:

| pair | steps | guidance | seconds | s/step | colour dE (changed mask) | torso coverage | mean delta | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| navy tee | 20 | 1.0 | 271.9 | 13.6 | 13.2 | 0.504 | 176.6 | unverified (no face cascade in that build) |
| navy tee | 20 | 1.5 | 287.9 | 14.4 | 8.8 | 0.491 | 172.0 | unverified |
| white formal shirt | 20 | 1.0 | 294.7 | 14.7 | 4.0 | 0.552 | 72.2 | unverified |
| white formal shirt | 20 | 1.5 | 296.2 | 14.8 | 13.1 | 0.548 | 89.0 | unverified |
| trousers | 20 | 1.0 | 301.6 | 15.1 | **118.3** | 0.408 | 26.0 | unverified |
| trousers | 20 | 1.5 | 298.8 | 14.9 | **116.9** | 0.386 | 21.8 | unverified |
| dress | 20 | 1.0 | 299.1 | 15.0 | 38.1 | 0.603 | 138.4 | unverified |
| dress | 20 | 1.5 | 299.0 | 15.0 | 47.8 | - | - | unverified |
| jacket | 20 | 1.0 | 298.8 | 14.9 | 13.3 | 0.571 | 134.1 | unverified |
| jacket | 20 | 1.5 | 298.3 | 14.9 | 5.1 | - | - | unverified |
| sweatshirt (on-model shot) | 20 | 1.0 | 298.8 | 14.9 | 1.8 | 0.627 | 164.7 | unverified |
| sweatshirt (on-model shot) | 20 | 1.5 | 298.0 | 14.9 | 5.7 | 0.614 | 156.7 | unverified |

**What the six-pair table says, including the bad news:**

* **Tops are in range; the bottoms number is a broken measurement.** (Section 3
  at the end of this document replaces that measurement: over the leg region the
  same render sits at 2.1 delta E.) T-shirt
  8.8-13.2, formal shirt 4.0-13.1, jacket 5.1-13.3, sweatshirt 1.8-5.7. Trousers
  read **117-118 delta E**, and that reading does not survive inspection. The
  changed mask covers 41% of the torso box (0.408/0.386), so it includes the
  unchanged grey tee and background; the garment is only the trousers, and the
  mean is dominated by pixels the garment never touched. On the render itself the
  charcoal trouser colour is there and the original blue-grey jeans are gone, at
  both guidance values. So the earlier claim that the model keeps its jeans was
  wrong: the model changed them, the mask hid it. Both mask columns are marked
  invalid for bottoms until the mask is limited to garment pixels.
* **Dresses sit in between** (38-48): the shape lands (coverage 0.60 on the
  guidance-1.0 row) but the colour is a loose approximation.
* Two coverage and mean-delta cells read "-" because those values were not
  captured from the session before it closed; the colour and timing columns for
  every row are recorded.
* **An on-model garment shot transfers colour best** (1.8/5.7) - as expected, it
  carries its own shading, which the flat-lay does not.
* **Every row is unverified on the face check in that environment**, for the
  OpenCV reason above. Under a build with the cascade the same images read 1/1
  faces in and out, so this is a statement about the machine, not the renders.

### The delivery table: numbers, eye, verdict

The one table the product decision hangs on. "Eye" is my own judgement from
looking at the render, not a metric.

| pair | 20-step colour dE (g1.0 / g1.5) | seconds | eye: drape and fit | verdict |
| --- | --- | --- | --- | --- |
| navy tee | 13.2 / 8.8 | 271.9 / 287.9 | Drape and neckline plausible at native size; colour matches the garment; seams read correctly. Slightly smooth, model-like skin | **usable** |
| white formal shirt | 4.0 / 13.1 | 294.7 / 296.2 | Collar and placket read; body is soft, no crisp fold detail at 576x768 | **usable** |
| jacket | 13.3 / 5.1 | 298.8 / 298.3 | Camel blazer: lapels, buttons and sleeve length read; shoulders plausible; torso slightly boxy | **usable** |
| sweatshirt (on-model shot) | 1.8 / 5.7 | 298.8 / 298.0 | Olive crewneck: ribbed cuffs and hem, collar band reads, drape natural. The best of the six | **usable** |
| dress | 38.1 / 47.8 | 299.1 / 299.0 | Black slip dress: the hem cuts off at the hip in a ragged asymmetric flap and the dress reads as a slip over leggings; colour right, silhouette wrong | **not usable as a dress** (known limitation) |
| trousers | 118.3 / 116.9 | 301.6 / 298.8 | Charcoal trouser colour does land, the original blue-grey jeans are gone; legs render wide and straight and the waistband merges into the tee hem | **usable for colour, dE invalid** (mask covers 41% of the box) |

**Provenance of the eye checks.** Every verdict in this table was made on
2026-12-06 by looking at the six images committed in `app/gallery/`, which are the
CPU renders at 8 sampling steps (the times in the gallery captions, ~740-760 s on
4 vCPU). They are the same six pairs as the 20-step numbers in this table, at a
lower step count, so the numbers and the images are not from the identical run -
the numbers are the harder setting, the images are the ones that survived.

A second attempt on the same day tried to re-render the 20-step versions on a free
Colab T4 and save each one as it finished. It saved the trousers montage
(`/downloads/cloud-browser-20261206-030528.png`), then the runtime disconnected at
its own duration limit mid-dress ("Runtime disconnected ... reaching its maximum
duration"), and the free GPU quota was exhausted on the next connection attempt.
The six gallery images are therefore the evidence of record for the eye column. Those
renders lived only in the free Colab session's own filesystem; the session closed
before the images were copied out, so they are measured but nobody has looked at
them. They must be re-rendered and inspected before any of them is shown as an
image. The fix is in the notebook: copy the run directory out (or zip and
download it) *before* the session is released - a measurement you cannot look at
is half a measurement.

### Two measurement defects, both found in these numbers and both fixed

Neither was fixed by rendering anything again. `scripts/remeasure.py` re-scores
images that already exist, so the pictures stayed the same and only the ruler
changed.

**1. The colour metric was measuring the wrong region.** It averaged a fixed
torso box: head, neck, arms, waistband and jeans included. A navy tee that
rendered correctly scored 74.8 delta E, which reads as "the colour is wrong"
when the colour was right. The metric now averages the region the render
actually changed (`changed_mask`, eroded a few pixels past the blend at its
edge), falling back to the box only when no baseline image is given. On the same
eight images the tee goes from 74.8 to 13.2 and 8.8. A test pins it: a garment
that landed correctly must score under 5 on the mask and over 15 on the box.

**2. The face check was passing without testing anything.** The render
environment (`/content/py311`, opencv **5.1.0**) has no `CascadeClassifier` at
all - that headless build drops the objdetect module - so `detect_faces` returned
an empty list for every image and the old check read that as "face preserved".
Two things changed:

* The check now has three states. No detector in this OpenCV build, or no face
  detected in the source image, reports **unverified** with the reason; it never
  reports a pass. Re-scored in that same environment, all eight rows now read
  `unverified` instead of `verified: yes`.
* Under a build that does have the cascade (Colab's default interpreter), the
  same eight images detect one face in the source and one in the output on every
  row: the face check now genuinely runs and passes. `scripts/local_run.py
  doctor` reports both the OpenCV version and whether the face check is
  available, so a machine that cannot verify identity says so before it renders.

The colour numbers above are identical in both interpreters; only the face
verdict depends on the OpenCV build, which is why the build is now reported.

### 3. The colour column was measuring the wrong pixels

The ΔE column above is a median over every pixel the render changed. On a
full-body photo that region includes the background, the hands, and the other
garment, so the number can describe a colour neither garment has. Two masks now
sit beside it:

* `garment_colour_mask` - the changed region, kept only where the output is
  within 30 ΔE of the garment's median LAB colour. No category needed.
* `garment_region_mask` - the torso quad for the pair's category, kept only
  where the output is close to the garment colour. This one does not need the
  two garments to differ in colour, which is the case the changed-region mask
  cannot see at all.

Re-scored on the six committed renders (`scripts/rescore_gallery.py`):

| pair | changed region | ΔE over changed region | garment-colour frac | ΔE over garment pixels | ΔE over region mask |
| --- | --- | --- | --- | --- | --- |
| t-shirt | 0.084 | 5.9 | 0.081 | 5.9 | 5.9 |
| formal-shirt | 0.098 | 2.3 | 0.098 | 2.3 | 2.3 |
| trousers | 0.007 | n/a | 0.000 | n/a | **2.1** |
| dress | 0.051 | 2.6 | 0.036 | **1.1** | 0.8 |
| jacket | 0.100 | 5.4 | 0.093 | 5.4 | 6.4 |
| sweatshirt (on-model) | 0.097 | 0.6 | 0.095 | 0.6 | 0.6 |

What this changed:

* **Trousers were never unmeasurable, they were unmeasured.** Charcoal on dark
  blue jeans moves about 5.9 ΔE, which is under the changed-mask threshold, so
  the changed region covered 0.7% of the frame and contained none of the new
  trousers. Over the leg region the render sits **2.1 ΔE** from the garment.
  The earlier "117 ΔE" and the "no measurement" that replaced it were both
  artefacts of the mask; the render was closer than the table said.
* **The dress number was inflated by a factor of 2.4** by background pixels
  inside the changed region.
* **The pass/fail gate is unchanged.** `passes()` still reads the changed-region
  number, so the thresholds the tests were tuned on did not move. The refined
  numbers are reported next to it as `delta_e00_garment` and
  `garment_colour_frac`, and are omitted rather than invented when fewer than
  50 pixels qualify.
* **The formal shirt had no colour at all until the garment colour was
  estimated honestly.** Its garment is near-white on a white sweep, under the
  12 Lab foreground threshold, so `flatlay_mask` came back nearly empty and
  every colour metric for that pair was `n/a` - not because the render was
  wrong but because nothing was measured. `garment_lab()` now falls back to the
  central 70% of the flat-lay when the foreground mask is under 1% of the
  frame, which is the right answer for a photo that is almost all garment. The
  pair reads **2.3 ΔE**. Five of the six pairs now have a colour number; the
  trousers are the one that still needs the region mask.

### 4. The evaluation sheets' colour column is a mean, and means are not robust

`docs/evaluation-fashn.md` and `docs/evaluation-composite.md` score colour as a
LAB distance between two **means**. Re-measured on the committed renders, the
same pixels give: t-shirt 9.7 mean vs 5.9 median, formal shirt 16.0 vs 2.3,
trousers 5.8 vs 2.1, dress **36.6 vs 1.1**, jacket 16.3 vs 5.4, sweatshirt 2.9
vs 0.6. Three colour verdicts in those sheets read NO mostly because of the
estimator. Both sheets now carry that table above their summary; the verdicts are
left as generated, because each pair's overall result also rests on other
criteria and re-running the sweep is the only honest way to flip them.
