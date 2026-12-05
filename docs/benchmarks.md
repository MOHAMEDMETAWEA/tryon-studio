# Benchmarks

Measured, not estimated. Every number below comes from `scripts/benchmark.py`
running on a named machine, and the images it produced are committed next to
this file. Anything not yet measured says so.

## Method

One fixed set of pairs, run through every engine:

| pair | person | garment | category |
| --- | --- | --- | --- |
| t-shirt | `examples/person_generated.png` | `examples/garment_flatlay_generated.png` | tops |
| formal-shirt | `examples/person_generated.png` | `examples/garment_formal_shirt_generated.png` | tops |
| trousers | `examples/person_generated.png` | `examples/garment_trousers_generated.png` | bottoms |

All three people are AI-generated for this project. No real person's photo is in
this repository.

```bash
python scripts/benchmark.py --engine <engine> --pairs examples/pairs.json --out bench/<engine>
```

Per pair it writes the output, a contact sheet (person, garment, result) and a
row of mechanical metrics. The metrics catch the failure modes a person notices
at a glance; they do not judge beauty. Human scoring of drape, edges, and
whether the face and hands survived is recorded by hand, below.

| metric | what it means |
| --- | --- |
| `changed` | share of the whole frame that changed |
| `coverage` | share of the torso region that changed by more than 10 (summed RGB) |
| `mean delta` | mean summed RGB difference over the torso region, 0-765 |
| `colour delta` | LAB distance between the garment's own colours and the region it landed in |
| `sharpness` | variance of the Laplacian on the output |
| `faces` | faces still detectable in the output |
| `verified` | did `verify_result` pass |

## `composite` (CPU baseline, no AI)

Machine: 1 vCPU, 2 GB RAM, no GPU, Python 3.11.

| pair | seconds | changed | coverage | mean delta | colour delta | sharpness | faces | verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t-shirt | 0.6 | 0.070 | 0.673 | 184.7 | 81.7 | 149.2 | 1 | yes |
| formal-shirt | 0.5 | 0.007 | 0.079 | 7.1 | 43.9 | 110.6 | 1 | NO |
| trousers | 0.6 | 0.087 | 0.825 | 145.4 | 85.7 | 261.9 | 1 | yes |

It is fast, and it is not a try-on. Look at the contact sheets in
`docs/benchmark-images/`:

- The garment lands as a quadrilateral with straight, visible edges. Nothing
  wraps around the body.
- The original garment stays visible around the paste: on the t-shirt pair the
  grey tee's sleeves and hem still show.
- Shading and folds of the garment in the photo are not transferred, so the
  patch reads as a sticker.
- The formal shirt (white on a light tee) changes so little that the result looks
  untouched; that pair is reported as a failure, which is why the verifier now
  checks coverage and mean delta, not just the share of changed pixels.

Conclusion: `composite` is a plumbing check and an offline fallback for the
pipeline, not a product output. It cannot be presented as a virtual try-on.

## `fashn` (quality engine, Apache-2.0)

Run in progress on a GitHub-hosted CPU runner (4 vCPU, 16 GB), workflow
`benchmark.yml`, 8 sampling steps. Numbers and images go here when it finishes.

| Machine | Steps | Time per image |
| --- | --- | --- |
| CPU, 4 vCPU (GitHub Actions) | 8 | measuring |
| GPU, ~8 GB VRAM | 30 | not measured here; the model card reports ~5 s on an H100 |

## Candidate engines and their licences

The licence decides whether an engine can ship at all; quality decides the order
after that. Survey: [fashiolabs.com/blog/open-source-virtual-try-on-compared](https://fashiolabs.com/blog/open-source-virtual-try-on-compared).

| engine | code licence | weights licence | commercial use | status |
| --- | --- | --- | --- | --- |
| FASHN VTON v1.5 | Apache-2.0 | Apache-2.0 (model card) | yes | shipped engine |
| Qwen-Image-Edit + LoRA | Apache-2.0 | Apache-2.0 | yes | ~20B params; not runnable on CPU or a 16 GB runner |
| IDM-VTON | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | no | reference only |
| CatVTON | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | no | reference only; ~8 GB VRAM |
| OOTDiffusion | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | no | reference only |
| StableVITON | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | no | reference only |
| Leffa | MIT (code) | research-trained weights, terms unclear | unclear | not shipped until the terms are clear |

A non-commercial engine may be used to judge what good output looks like. It is
never wired into this project's engine list.
