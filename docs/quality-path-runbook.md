# Running the quality path

"Quality path" means the real engine: `--engine fashn`, 30 steps, output 576x768 (the size the
pipeline returns; the model card says 576x864).
This page is the answer to "how do I run it, and where is the proof it runs".
Every number below has a file next to it. If a number is not here, it has not been
measured on that machine yet.

## What runs

```bash
pip install -e ".[fashn]"
pip install "fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5.git"
python scripts/download_weights.py --weights-dir weights
tryon-studio --person image_00006_00.jpg --garment cloth_00006_00.jpg \
             --category tops --engine fashn --steps 30 --consent --out outputs/

(the two files above are a real pair from `TryOnVirtual/VITON-HD-TEST`; every
`image_NNNNN_00.jpg` has a matching `cloth_NNNNN_00.jpg`. `--out` is a directory,
and `--consent` is required before the CLI will run.)
```

Or the same thing in Python, which is what the API and the Space app do:

```python
from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.base import get_engine

request = TryOnRequest(
    person=person_pil, garment=garment_pil,
    category=Category.TOPS, garment_photo_type=GarmentPhotoType.FLAT_LAY,
    steps=30, guidance_scale=1.5, consent=True, engine="fashn",
)
result = get_engine("fashn").run(request)   # result.images[0], result.elapsed_s
```

## Measured, with the file each number comes from

| machine | steps | seconds per image | source |
| --- | --- | --- | --- |
| 4 vCPU / 16 GB, no GPU (GitHub runner) | 8 | 737.6-756.2 | `docs/benchmarks.md`, run 47564354141, commit `5a2c976` |
| free Colab Tesla T4 15 GB | 30 | 445.8 and 434.6 | `docs/t4-remaining-pairs-20261207.md` |
| free Colab Tesla T4 15 GB | 30 | 468.3 and 499.4 (15.6-16.3 s per step) | `docs/benchmarks.md` |
| FASHN's own ZeroGPU A10G Space | 30 | 27.1 (t-shirt) and 10.8 (trousers) | `docs/fashn-space-run.log` |

The A10G row is the one that shows what a GPU is worth: 27 seconds against 468 on
a T4, and 737 on CPU. The per-step number on the T4 (15.6 s) is what rules out a
live camera: 200 ms per frame is the budget, and this is not within two orders of
magnitude of it.

## Proof it produces a real try-on, not the input back

* `docs/render-provenance-20261208.md`: eight renders traced to the machine that
  made them (FASHN's zero-a10g Space) and two to a Colab T4, with the settings and
  the output size for each.
* `app/gallery-real/`: ten full-size renders with their measured seconds in
  `index.json`.
* `docs/evaluation-fashn.md` and `docs/evaluation-fashn.json`: the same pairs
  scored criterion by criterion.

## Where it cannot run right now

* **This development machine**: 1 vCPU, 1 GB RAM, no torch, no weights. The CPU
  row above needed 4 vCPU and 16 GB; 1 GB would not finish.
* **Free ZeroGPU quota**: spent. A render through FASHN's Space fails in about 2 s
  with `QuotaExhausted: You have exceeded your ZeroGPU runs limit. Authenticate
  with a Hugging Face token for more quota`.
* **Free Colab**: the last session was refused on quota (6 Dec).

The route that removes the dependency on someone else's quota is our own Space:
`space/` holds the package and `docs/space-deploy.md` holds the checklist. It needs
an account that is eligible for ZeroGPU hardware.

## What to record after any new run

Append to this table: machine, steps, seconds, and the file holding the log or the
image. A render without a file is a claim, and claims are not numbers.
