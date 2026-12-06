# Agreed scope checklist

Every item the owner and I settled for this project, in one place, with its
current state and the evidence for that state. Nothing is dropped silently, and
nothing is called done here unless it can be shown on the live product or in a
measured run.

Source of the scope: the owner's own voice notes of 5 December 21:35 and
6 December 00:01, and the decisions taken with him since. Where the two
conflict, the later note wins.

Status words, used strictly:

| Status | Meaning |
| --- | --- |
| **verified** | True on the live product or in a run whose output is in the repo, and I have looked at it. |
| **partial** | Works, but a stated part of the item is missing or fails on measured cases. |
| **open** | Not built yet. No claim is made about it anywhere. |
| **blocked (compute)** | Needs a GPU we do not have on the free tier; the work is specified and waits on that. |
| **ruled out** | Deliberately not this stage, and the README says so. |

## A. The two product modes

The owner's requirement, in his words: either (1) give it my photo and a photo of
the garment and it shows me wearing it, real to the point I cannot tell, or (2) a
live camera: upload the garment, open the camera, and see myself in the feed
wearing it, moving with me.

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| A1 | Photo + garment in, a photoreal image out | **partial** | `fashn` engine runs the real FASHN VTON v1.5 weights; six pairs rendered and measured, images in `app/gallery/` and `docs/evaluation-images/`; times 737.6-756.2 s on 4 vCPU | Realism is not at the brand bar: 576x768, fit and drape are the model's approximation, 3 of 6 measured pairs fail on colour or halo (see C) |
| A2 | Live camera mode | **open** | No camera code exists in the repo (`grep -ri camera src app` returns only README prose) | Whole mode. Also a compute question: one frame costs 13-16 s per sampling step on a free T4, so a live feed is not possible on free compute |
| A3 | Full outfit in one pass (top and bottom together) | **open** | `Category` has tops, bottoms, one-pieces; the engine takes exactly one garment per request | The engine does not accept multiple garments. What it does with two is: it cannot be asked. Needs a multi-garment conditioning path, or a documented composition stage that is labelled as one |
| A4 | Garment types beyond the torso: caps, scarves, shoes, bags | **open** | `Category` has no slot for them; FASHN VTON is a garment model | Same as A3 |

## B. Coverage: every garment, every person

The owner's requirement: try every garment on every kind of person, men, women,
children, every age, every size and shape, and show where it breaks.

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| B1 | Tops, shirts, jackets, trousers, dresses | **verified** as inputs, **partial** as output | Six measured pairs cover t-shirt, formal shirt, trousers, slip dress, blazer, sweatshirt-on-model (`docs/evaluation-fashn.md`) | Fidelity per type is uneven, now measured with the corrected metric: tops 1.8-13.3 dE (usable), dress 38-48 (colour approximated), trousers 117-118 dE but the number is invalid (mask covers 41% of the box and includes the tee); the render does show the garment colour, so this is an open metric defect, not a model failure. Jacket and sweatshirt renders were never inspected by eye |
| B2 | Men, women, children, ages, body sizes | **open** | Every image in the repo is AI-generated and adult. No child, no plus-size, no elderly subject has been run | A real coverage matrix. Children need a decision first: the market bar (Google's own try-on) restricts to 18+, and generating minors in garments is a policy risk, not just a test gap |
| B3 | Hard cases: crossed arms, long hair, busy patterns, colours near skin tone, side poses | **open** | `docs/retail-tryon.md` names them as the failure modes the market hides | The set has to be built and run, with the failures published |

## C. Realism and quality

The bar the owner set: real enough that Zara would use it instead of their own.
Measured, not claimed.

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| C1 | No blind face swap or face paste | **verified** | No face-paste code exists; identity is preserved by conditioning only | Nothing. This is a constraint to keep, and a test guards against a paste path being added |
| C2 | Identity preserved and verified | **partial** | Face check now has three states and can no longer pass untested: no cascade in this OpenCV build, or no face in the source, reports unverified with the reason (`pipeline.py`, tests). On the eight T4 renders, a build with the cascade finds one face in source and output on every row; in the render environment (opencv 5.1.0, no objdetect) all eight now read unverified instead of a false pass | No learned face-similarity metric (ArcFace-class embedding). The agreed evaluation set names face similarity explicitly |
| C3 | Garment fidelity: logos, text, pattern, stitching | **partial** | Garment similarity (DINOv2) and OCR text survival are implemented in `metrics.py`; print floor fails on every measured pair at 576x768 | Resolution is the binding constraint; local detail restoration at logos and zips is not built |
| C4 | Colour accuracy, measured | **partial** | CIEDE2000 in `metrics.py`, garment-region colour correction in `colorfix.py`. `scripts/benchmark.py` now measures colour on the region the render changed instead of a fixed torso box: the navy tee went from 74.8 to 13.2 dE on the same image, a test pins mask-vs-box | 13 dE is still a visible difference, not a match. Correction is measured on synthetic fixtures, not yet on real renders end to end |
| C5 | Product-page resolution | **open, measured** | Native output 576x768/576x864 | A reference-guided super-resolution stage that the gate rejects when OCR or garment similarity drops. Not started — `docs/superres.md`: bicubic beats both open SR models on PSNR and they overshoot the truth's high-frequency energy by 1.6-7.6x |
| C6 | Fabric texture retention | **partial** | Reported per pair; survives on cotton and denim, lost on wool at this size | Tied to C5 |
| C7 | Lighting and shadow consistency | **partial** | Scored in the evaluation sheet (halo, lighting consistency) | Two measured pairs fail halo |
| C8 | Fit and size, advisory only | **partial** | `fit.py`: estimate from measurements with an explicit `borderline` margin | Never presented as exact. Needs real garment size charts to be more than a demo |
| C9 | Evaluation is a set, not a number | **partial** | Colour delta E, SSIM, DINOv2 garment similarity, OCR, sharpness, face and background region checks, all in `scripts/evaluate.py` | LPIPS is named in the agreed set and is **not implemented**. The human A/B has not been run |
| C11 | No path returns the input image as a result | **verified** | The composite engine refuses (`EngineFailed`) when the garment cut-out covers under 20% of its box, or when the composed frame is pixel-identical to the input; tests cover both. API returns 400 with the reason, CLI exits 3 | Nothing. The quality engine cannot return an unchanged frame either: a diffusion render always moves pixels |
| C10 | Quality gate wired to retry, comparing attempts | **verified** | `refine.py` gate plus, since commit 6771757, per-attempt diagnostics and best-candidate selection in `agent.py`; the mechanical verifier is the only acceptance gate | Thresholds still need calibrating on renders judged good by eye |

## D. Market benchmark

The owner's requirement: look at Zara and the others who actually ship this, take
the highest of them as the bar.

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| D1 | How the market does it, from their own sources | **verified** | `docs/retail-tryon.md`: Zara, ASOS, Google Shopping, Walmart, H&M | It is a snapshot; needs a re-read before any external claim |
| D2 | Google Shopping as the realism bar | **verified** as the reference | Its published behaviour: one uploaded photo, saved for reuse, tops/bottoms/dresses only, 18+ | The gap to it is resolution and sampling, not architecture |
| D3 | FASHN against Leffa on the same pairs | **blocked (compute)** | Not run. Leffa needs a GPU; the free CPU runner cannot render it in a reasonable time | Needs a free GPU session. Leffa's licence caveat is written down in the README Plan |
| D4 | Effect of sampling: 8 steps against 30 | **verified** on four pairs | T4, parser-free: 8/20/30 steps all at 13.6-14.9 s/step; the 20-vs-30 table in `docs/benchmarks.md` shows three of four rows moving less than 1 dE for +50-63% time | Detail is not what these metrics measure, so "30 buys nothing" is a statement about the measurement, not proof the model stops improving |

## E. Engineering and licences

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| E1 | Open weights only, no hosted AI API | **verified** | Every engine runs locally; `tests/test_offline.py` blocks sockets and proves the pipeline needs no network | Nothing |
| E2 | Built from scratch, not wrapped around someone's product | **verified** | Own agent loop, own verifier, own metrics, own composite engine; the diffusion model is a dependency, and the README says so plainly | Nothing |
| E3 | Commercial-clean licences | **partial, fix implemented** | FASHN VTON v1.5 weights are Apache-2.0; the repository is Apache-2.0. The NVIDIA-licensed human parser is no longer used: `src/tryon_studio/engines/own_parser.py` installs our own segmenter before `fashn_vton` is imported, and `scripts/download_weights.py` no longer fetches its weights. Proved by unit tests (shim replaces an installed package; the engine installs it before the import) and by `scripts/colab_probe.sh`, which uninstalls the parser package and fails if it gets imported | Proved by a real render on a free T4 with the parser package uninstalled: `RENDER OK ... 576x768 in 114.5 s`, and the only parser module loaded was our shim (`docs/benchmarks.md`). Commercial caveat stays: the FASHN weights are Apache-2.0 but a render is also a product of its training data, and this is not legal advice |
| E4 | Tests and CI | **verified** | 88 tests, no network, no weights, synthetic fixtures; CI runs ruff, mypy and pytest on every push | Coverage of the new camera and outfit paths when they exist |
| E5 | Benchmark tooling that does not overwrite history | **verified** | `scripts/benchmark.py`: sweeps over steps, guidance, seeds and samples; config-hashed run ids; append-not-overwrite results | Nothing |
| E6 | Ablation table: baseline, plus gate, plus colour, plus resolution | **open** | Named in the README Plan | Needs the stages finished first |
| E7 | Repo hygiene | **verified** | Caches ignored and untracked; branch-per-change; `main` only after checks | Nothing |
| E8 | A wrong metric is fixed on the same pixels, not on new ones | **verified** | `scripts/remeasure.py` re-scores a run's existing images and writes both the old and new number per row; used for the eight T4 renders | Nothing |

## F. Delivery and honesty

| # | Item | Status | Evidence | What is left |
| --- | --- | --- | --- | --- |
| F1 | On GitHub, public, pushed | **verified** | https://github.com/MOHAMEDMETAWEA/tryon-studio | Merge `agent/tryon-work` to `main` once CI is green |
| F2 | Live and usable without installing anything | **verified** | https://tryon-studio-q9g3.onrender.com, gallery first, live try-on last, measured times on the page | The free instance is 0.1 CPU: a try-on takes 15-20 s there and the composite is what runs live |
| F3 | Brand-level interface | **partial** | One page, reordered so the real renders lead and the honest composite demo follows | Not the two-mode product the owner described: no camera, no outfit builder, no account, no saved looks |
| F4 | Every claim in the docs is true today | **partial** | The evaluation sheets and README limits are generated from real runs | Stale rows found and being fixed: the Status table still says the web UI is not built, and the test count still says 23 |
| F5 | Free compute, and the cost of more stated before spending | **verified** | Colab T4 session run through the notebook in `notebooks/`; nothing paid has run | Paid GPU is needed for D3, D4 and A2, and the number goes to the owner before anything is spent |
| F6 | 3D and cloth simulation | **ruled out** for this stage | README Plan says so | A later research track |

## What this checklist says overall

Two things are true at once. The engineering is real and measured: a working
quality engine, a verifier, metrics, tests, CI, a live page, and an agent that
compares its own attempts. The product the owner described is not finished: the
camera mode does not exist, full outfits do not exist, the resolution is below
product grade, and the parser licence blocks a commercial sale.

The realism bar is the one that matters most and the one furthest away. Nothing
in this file claims otherwise.
