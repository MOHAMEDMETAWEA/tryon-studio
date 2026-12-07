# Live mode: what it can be when nothing may be paid for

The owner asked for a camera: upload a garment, open the camera, see yourself
wearing it while you move. He also ruled out paying for anything. This file is the
design that follows from those two facts, with the measured numbers that force it.
Written 7 December 2026.

## The numbers that decide the design

| what | measured | where |
| --- | --- | --- |
| one sampling step, FASHN v1.5, 576x768, bf16, on a free Colab T4 | **15.6 s** | `docs/benchmarks.md` |
| a whole 30-step render, same machine | 468 s | same |
| composite engine, 4 vCPU, per frame | **0.2-0.6 s** | `benchmarks/matrix-composite/results.json` |
| composite engine, the free web host (0.1 CPU) | 15-20 s | the live page's own note |
| FASHN on the public Space, warm, shared free GPU | 10.6-27.8 s | `docs/evaluation-fashn.md` |
| a camera needs, to feel live | under 200 ms/frame; 67-100 ms is "responsive" | `docs/camera-latency.md` |

One diffusion step on free GPU hardware is 15.6 s. A camera needs 200 ms. That is
78 times too slow, for **one** step, before the model even finishes. So a
diffusion model cannot be the camera on free compute, and no amount of engineering
changes that: it is the wrong model class for the budget, not a tuning problem.

## What the design is

Three layers, each honest about which one it is.

**1. The preview: a client-side warp, in the visitor's own browser.**
The garment is fitted to the visitor's shoulders and torso in JavaScript on the
device, using pose landmarks from MediaPipe (Apache-2.0, runs in the browser, no
server, no GPU bill). This is the same *idea* as the composite engine, moved off
the server, so it can run at camera rate. It is a preview and it is labelled as
one on every frame: the garment is pasted and bent, folds and lighting do not
follow the body (`docs/composite-limits.md` says exactly where that breaks).
Nothing leaves the device in this layer.

**2. Capture: freeze one frame and ask for a real render.**
The visitor presses capture. That one frame plus the garment goes to the real
engine through the queue already written (`src/tryon_studio/queue_render.py`), and
the page shows the queue's own honest sentence while it waits: waiting, rendering,
out of daily quota with the Space's own retry time, unreachable, failed. A real
render takes 10-30 s warm and can be refused for the rest of the day. That is
stated before the capture button, not after.

**3. The still, shown beside the preview.**
When the render arrives it appears next to the frozen preview frame, labelled
"real engine" against "preview", so the difference is visible rather than argued.

## Why not "live diffusion"

Because it is 78x over budget on free hardware, and the paid hardware that fixes
it is ruled out. The three ways to get under 200 ms - a warping/flow model, a
distilled 1-2 step model, or a real GPU - are all in `docs/camera-latency.md`,
and all of them either need training compute or rented hardware. None of them is
reachable under "free only".

## What this mode does not claim

* The preview is not a try-on. It is a pasted garment that moves with the body.
* The camera will not be 30 fps on a phone that is also running pose estimation;
  the honest target is "smooth enough to frame yourself", and the measured frame
  rate on a real phone has not been taken yet. When it is, it goes here.
* A real render is one frame, not a stream. The visitor gets one photograph of
  themselves in the garment, not themselves moving in it.

## Order of work

1. Pose landmarks in the browser and the warp, on a still image first: proves the
   preview looks like the composite engine's output without a server. Free, no GPU.
2. Camera capture and the frame loop, with the frame rate printed on screen. Free.
3. Wire capture to the queue and show the three states. The backend exists; this is
   the page. Free.
4. The privacy line before the camera opens: the preview stays on the device, and a
   captured frame goes to Hugging Face's public Space for the real render. Free.
5. Measure the frame rate on a real phone and write the number here. Needs a phone,
   not a GPU.
