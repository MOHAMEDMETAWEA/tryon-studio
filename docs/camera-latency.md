# The camera path: what "live" costs, and what is honest

The owner's second mode is a camera: upload the garment, open the camera, see
yourself wearing it while you move. This file states the latency budget, what has
actually been measured, which model class can meet the budget, on what hardware,
and at what price. Nothing here is a promise; the measured numbers are marked
measured, and everything else is marked as an estimate with its basis.

## The budget

A frame rate feels continuous at about **30 fps (33 ms/frame)**. It feels
*responsive* at **10-15 fps (67-100 ms)**. Below about **5 fps (200 ms)** the
delay between moving and seeing yourself move becomes obvious, and the illusion
of wearing the garment breaks.

So the target the owner asked for, **under ~150-200 ms per frame**, is the floor
for a camera that feels live. It is not a stretch goal; it is the entry ticket.

## What has been measured, on this project

| Machine | Configuration | Measured | Source |
| --- | --- | --- | --- |
| Free Colab Tesla T4 (15 GB) | FASHN VTON v1.5, 576x768, bf16, 30 steps | **15.6 s per sampling step**, 468 s per image | the run in `docs/benchmarks.md` |
| 4 vCPU GitHub runner (CPU) | same model, 8 steps | 737-756 s per image | `docs/evaluation-fashn.md` |
| 4 vCPU (CPU) | composite engine | 0.2-0.6 s per frame | `benchmarks/matrix-composite/results.json` |

One sampling step at 576x768 costs about 15.6 s on a T4. That single number rules
out every diffusion-based camera on free hardware: even a one-step model would be
15 s per frame there.

## What the model class has to be

Three ways to get under 200 ms, in order of how much they cost in quality:

1. **A warping/flow network, not a diffusion model.** The HR-VITON and GP-VTON
   family warps the garment onto the person with a CNN and a flow field. These are
   single-forward-pass models: sub-second on a modern GPU is their normal regime.
   Quality is below a diffusion render on logos, folds and lighting, which is
   exactly the trade a camera makes.
2. **A distilled few-step diffusion.** Take FASHN's weights and distill to 1-2
   steps at a reduced resolution (384x512). This keeps the model's look but costs
   a distillation effort, and the lower resolution is visible.
3. **A two-window honest fallback, which is what runs today.** A fast labelled
   preview (composite, 15-30 fps) for framing, and the real quality frame arriving
   every few seconds with its own latency printed on it. This is not the owner's
   camera mode; it is what is achievable before a real-time model exists, and it
   never claims to be live.

## The hardware that can hold 200 ms

| Class | Example | Enough for | Not enough for |
| --- | --- | --- | --- |
| Laptop GPU, 6-8 GB | RTX 4060 Laptop | FASHN at 4-8 steps, several seconds per frame: near-live, not live | 200 ms with a diffusion model |
| Desktop/workstation GPU, 24 GB | RTX 4090 | a distilled few-step model at reduced resolution, or a warping network at full rate | FASHN at 30 steps in real time |
| Datacentre GPU | A100 40/80 GB, H100 | a distilled 1-2 step model at 576x768, or a warping network with room to spare | nothing relevant here |

## What it costs per hour (reference only - this is not a plan)

Rented compute is off the table for this project: the owner has ruled out
spending, so no run in this repository may depend on a paid GPU. The prices
below are kept only so that the size of the thing that was ruled out is on
record, not as an option to pick.

Live list prices, checked 6 December 2026 on RunPod's own pricing page
(https://www.runpod.io/pricing):

| GPU | Price per hour |
| --- | --- |
| RTX 4090 | $0.89 |
| L40S | $1.09 |
| A100 PCIe 40 GB | $2.09 |
| A100 SXM 80 GB | $2.19 |
| H100 PCIe | $2.89 |
| H100 SXM | $4.39 |

A camera session of one hour on an A100 is therefore **about $2.09**, on an H100
about **$2.89**, on a 4090 about **$0.89**. The owner's own laptop costs nothing
per hour once it is in front of him, which is why the local runner targets it
first.

## What the full matrix would cost on a rented GPU (not run, and not planned)

Measured basis: 468 s per cell at 30 steps on a T4, and 125 s per cell at 8 steps
(468 / 30 x 8). The matrix is 3000 cells per engine.

| Run | GPU-hours (T4-equivalent) | Cost at $0.89/h (4090 rate) | Cost at $2.09/h (A100 rate) |
| --- | --- | --- | --- |
| 3000 cells, 8 steps | 104 h | ~$93 | ~$218 |
| 3000 cells, 30 steps | 390 h | ~$347 | ~$816 |

These are T4-equivalent hours. A 4090 or A100 is faster than a T4, so the real
bill should be lower, but **no 4090 or A100 timing has been measured on this
project yet**, so the number above is the honest ceiling, not a quote.

## What this file does not claim

* No frame rate on the owner's laptop has been measured. The local runner prints
  the measured seconds per frame on the first real frame; that number, not this
  table, is what decides whether his card can hold the budget.
* No sub-200 ms model has been built or benchmarked here. The warping-network
  option is the class to evaluate, and evaluating it needs a GPU this project
  does not have; rented compute is ruled out by the owner's decision, so it
  stays unevaluated rather than being quoted as a purchase.
