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
