# Waiting for the laptop

Everything below needs a real GPU. It is parked, not dropped: each row has the
exact command, the artifact to keep, and roughly how long it takes, so the work
can start the moment a machine with a GPU is available.

Written 6 December 2026, after the free-GPU attempts on Colab were stopped. The
reason is in the owner's own words: no hunting for free capacity, and the real
latency numbers wait for his laptop. Nothing here is a free-tier plan.

## The 30-minute window

If only half an hour of GPU time exists, run these three, in this order, and save
the artifacts as they appear.

| # | what | command | keep | time |
| --- | --- | --- | --- | --- |
| 1 | Latency truth at three step counts on real hardware | `PYTHONPATH=src:scripts python scripts/benchmark.py --engine fashn --out bench/laptop-latency --only t-shirt --steps 8 20 30 --guidance-scales 1.0 --seeds 42` | `bench/laptop-latency/results.json` (seconds and s/step per row) and the three PNGs | ~5 min |
| 2 | The six pairs at 20 steps, images saved as they finish | `PYTHONPATH=src:scripts python scripts/benchmark.py --engine fashn --out bench/laptop-six --only t-shirt,formal-shirt,trousers,dress,jacket,sweatshirt-onmodel --steps 20 --guidance-scales 1.0 1.5 --seeds 42 --mirror-dir bench/laptop-six-mirror` | `bench/laptop-six/` plus the mirror copy; then `PYTHONPATH=src:scripts python scripts/montage.py --dir bench/laptop-six --out docs/benchmark-images/laptop-six.png --columns 3 --height 640` | ~15 min |
| 3 | Re-score the new images with the fixed colour metric | `PYTHONPATH=src:scripts python scripts/remeasure.py --dir bench/laptop-six` | the printed table, pasted into `docs/benchmarks.md` | ~2 min |

Why these three: the numbers in `docs/benchmarks.md` that matter most were
measured on a free T4 and on 4 vCPU. Row 1 replaces the T4 estimate with a real
number, row 2 replaces the 8-step CPU renders (the only images anyone has looked
at) with 20-step ones, and row 3 keeps the colour column honest.

## The full backlog

| what | why it needs a GPU | what it answers | blocked on more than hardware? |
| --- | --- | --- | --- |
| Printed and patterned garment | a print is where warping and diffusion separate visibly; every test so far is a plain garment | does the pattern survive, stretch, or smear across the body? | no, but a garment image with a print has to be added to `examples/` first |
| Body and pose variety | one body, one standing pose, two generated people so far | how far the model holds outside a single silhouette | no; needs person images at different sizes and skin tones, and poses Google's own rules allow (hands visible, standing) |
| Categories we never render | tops, bottoms, dresses, one jacket and a sweatshirt only | cap, shoes, skirt, a full outfit | no for images; a cap and shoes need garment photos in `examples/` |
| Higher internal resolution | native output is 576x768, a product page wants 1500+ on the short side | what 768x1024 costs in seconds and what it buys in detail | maybe: the engine may not expose the size, which is a code question first |
| Camera mode, end to end | a diffusion step on a free T4 measured 15.6 s; a camera needs under 200 ms per frame | whether a one-pass warping/flow model is fast enough on real hardware | yes: a warping model has to be chosen and wired before the camera can be timed |
| Second seed per pair | every number here is seed 42 | how much of the quality difference is the seed | no |

## What is not waiting on a GPU

The camera page, the quality checks, the metric fixes, the interface, the tests
and the documentation all run on CPU and are the work that continues in the
meantime. `docs/camera-latency.md` holds the frame-budget arithmetic that the
laptop measurements will confirm or correct.
