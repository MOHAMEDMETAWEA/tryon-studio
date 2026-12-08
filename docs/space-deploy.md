# Publishing the quality engine as a Space

Status: **package ready, nothing published.** The files are in `space/`, the
publisher is `scripts/deploy_space.py`, and the only thing missing is an account
that is allowed to create a ZeroGPU Space.

## What is in the package

| File | What it is |
| --- | --- |
| `space/app.py` | Gradio app. Two images in, one image out. Wraps this repository's own engine: `get_engine("fashn")` and `TryOnRequest`, the same code the CLI and the API use. |
| `space/requirements.txt` | Installs this repository from GitHub (with the `[fashn]` extra), FASHN's pipeline package, `gradio==5.9.1` and `spaces`. |
| `space/README.md` | The Space card, with `sdk: gradio`, `hardware: zero-a10g` and the honest limits written on it. |
| `scripts/deploy_space.py` | Creates the Space and uploads `space/`. Refuses to do anything without `HF_TOKEN` and `--yes`. |

The weights are not in the package. On first use `app.py` downloads
`fashn-ai/fashn-vton-1.5/model.safetensors` and the two DWPose ONNX files into
`/data/weights`, the Space's persistent disk, once. It does **not** download the
FASHN human parser: this repository replaces it with its own segmenter
(`src/tryon_studio/engines/own_parser.py`) because that parser's weights inherit
NVIDIA's SegFormer licence.

## Why it is not published yet

A ZeroGPU Space needs an account that is eligible for ZeroGPU hardware (PRO, or an
account older than 30 days). The account we would publish from does not qualify
yet. The package is written so that the day it does, publishing is one command.

The free ZeroGPU allowance is also spent: a render through FASHN's own Space now
fails in about 2 seconds with

```
QuotaExhausted: You have exceeded your ZeroGPU runs limit. Authenticate with a
Hugging Face token for more quota
```

Our own Space would come with its own quota, which is the second reason to
publish rather than keep borrowing someone else's.

## Checklist

1. Confirm the hosting account can create a ZeroGPU Space (Settings → Hardware
   offers "ZeroGPU" for the account).
2. `HF_TOKEN=hf_... python scripts/deploy_space.py --space <user>/tryon-studio`
   first without `--yes` to see what it would do, then with `--yes`.
3. In the Space's Settings, set Hardware to ZeroGPU (the script does not request
   hardware).
4. Open the Space and render one pair from `sweep/src/` (a `*_0.jpg` person and
   the matching garment). Expect minutes on the first call: it downloads 7 GB of
   weights and builds the pipeline.
5. Record here: the render time, the output size, and whether the result looked
   right. Nothing above this line claims a number for this Space, and no number
   should be written until step 4 has run.
6. Render a second pair at 8 steps to see what the step count costs on A10G, so
   the slider's default has a measured reason.

## What this Space is not

It is not the live camera. One step of this model is about 15.6 s on a T4 and the
camera path needs 200 ms per frame, so the live page in this repository stays a
preview with a "shoot in quality" button. A Space does not change that arithmetic.

It is also not free at scale: ZeroGPU quota is per account per day, and a 30-step
render costs 600 declared GPU seconds (the declaration in `@spaces.GPU`). Lower
the declared duration and the step slider together if the quota matters more than
the last few steps.

## Cost

Publishing a public Space on ZeroGPU costs nothing on the hosting account. Nothing
here spends money, and nothing here asks for a card.
