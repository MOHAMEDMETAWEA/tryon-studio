# Architecture

## Goals

1. One contract: person image + garment image in, image out.
2. Run anywhere: a laptop with no GPU must still produce a result.
3. Never claim success without a check.
4. No hosted AI API. Open weights or nothing.

## What is ours and what is not

The model is pretrained (FASHN VTON v1.5, Apache-2.0) and the code is ours.
Nothing in the runtime calls a hosted AI API.

| Piece | Source |
| --- | --- |
| Try-on transformer weights | FASHN VTON v1.5, Apache-2.0, downloaded |
| Pose ONNX models | DWPose, Apache-2.0, downloaded |
| Human parser | FASHN, own licence, downloaded and cached |
| Engine interface, composite engine | this repository |
| Agent loop, verification, CLI, API, tests, CI | this repository |

Network policy: `scripts/download_weights.py` is the only step that downloads
anything. After it runs, inference reads local files and the Hugging Face cache.
`tests/test_offline.py` enforces this for the CPU path by blocking sockets.

## Layers

```
contracts.py    TryOnRequest / TryOnResult / Engine protocol / Category
safety.py       consent, size, category and bound checks
imageops.py     load, resize, save, sharpness, changed-pixel fraction
preprocess.py   face boxes, garment cut-out, person silhouette, torso quad
engines/        base (registry + resolution), composite, fashn
postprocess.py  colour matching, face paste-back, unsharp mask
pipeline.py     run_tryon() and verify_result()
agent.py        the analyse/plan/act/verify/retry loop and its report
cli.py, api.py  two thin surfaces over the agent
```

Nothing below `agent.py` knows about the network. `api.py` is the only module
that imports a web framework, and it is optional.

## Engine resolution

`resolve_engine()` prefers `fashn` when `torch.cuda.is_available()`, otherwise
`composite`. An explicit `--engine` wins if that engine reports itself usable.
`available()` never raises: it returns `(usable, reason)` so the CLI and the
`/health` endpoint can explain what is missing instead of crashing.

## Verification

`verify_result()` runs four checks against the first output image:

| Check | What it catches |
| --- | --- |
| `size_preserved` | engine resized the photo behind the caller's back |
| `garment_applied` | engine returned the input, or painted over everything |
| `not_blurred` | blank or collapsed output |
| `face_preserved` | the face disappeared from the result |

`garment_applied` measures the share of changed pixels inside the torso quad and
requires it to sit between 2% and 95%. Both ends matter: too little means
nothing happened, too much means the model repainted the whole photo.

## Agent loop

`TryOnAgent` records every step with a name, a verdict, a human-readable detail
and a duration. The report is JSON-serialisable and is what the CLI prints and
the API returns, so a failure is diagnosable without a debugger.

Retries vary the seed only. A smarter policy (adjust the crop, switch engine,
lower the resolution) belongs here once the GPU engine is measurable.

## Deployment plan

| Surface | Engine | Cost | State |
| --- | --- | --- | --- |
| Local CLI | either | free | working |
| GitHub Actions (manual workflow) | fashn on CPU | free | written, unmeasured |
| Render free web service | composite | free, sleeps when idle | planned |
| Hugging Face Space, ZeroGPU | fashn | free quota | blocked until the account passes the 30-day rule |

## Why a job queue is required next

A GPU try-on run is seconds, but a CPU run is minutes. Any HTTP endpoint that
runs the engine inline will time out behind a proxy. The next milestone moves
`agent.run` behind a queue with a job id, a status endpoint and a result URL.
