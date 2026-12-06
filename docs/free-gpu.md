# Free GPU routes, checked rather than assumed

Written 6 December 2026, after Colab refused a T4 twice in one day. Every row below
was checked against the provider's own page or its own error, not recalled. The
point of the page is that "free GPU" is four different doors with four different
locks, and knowing which lock is in the way is what stops a day being wasted.

| route | what it gives | what is in the way | status |
| --- | --- | --- | --- |
| Google Colab | T4, free, no card | per-account usage quota. Two sessions refused on 6 Dec: "Cannot connect to GPU backend - you cannot currently connect to a GPU due to usage limits in Colab." | blocked today, retry later |
| Kaggle Notebooks | T4 or P100, ~30 h/week, no card | GPU is only enabled for phone-verified accounts (Kaggle product feedback 751699; fast.ai's course page states it plainly) | blocked by policy: no phone verification for this account |
| Hugging Face ZeroGPU | RTX Pro 6000, 48 GB, free | hosting a ZeroGPU Space needs an account older than 30 days | blocked until ~30 Dec (account created 30 Nov) |
| Lightning AI | 50 free GPU hours, "No credit card. No commitments." (pricing page) | needs a new account | open, waiting on the owner's word |

## What runs without any of them

`scripts/colab_probe.sh` now takes `ALLOW_CPU=1`. On a CPU runtime it installs the
CPU torch wheel instead of the 2 GB CUDA one, runs the real engine anyway, and
prints every finished render as a base64 thumbnail into the cell output, because a
runtime that dies takes its filesystem with it and the log is the only copy that
survives. Minutes per diffusion step instead of seconds: slow, real, and free.

The composite engine needs none of this. It is not the product and
`docs/composite-limits.md` says exactly why.

## The one command, for whichever door opens

```bash
cd /content && rm -rf tryon-studio && \
  git clone -q -b agent/tryon-work https://github.com/MOHAMEDMETAWEA/tryon-studio && \
  cd tryon-studio && \
  MODE=sweep PAIRS=trousers,dress STEPS=8 GUIDANCE=1.0 ALLOW_CPU=1 bash scripts/colab_probe.sh
```

Drop `ALLOW_CPU=1` the moment a real GPU is available; the script prints which
hardware it used, so a CPU timing can never be mistaken for a GPU one.
