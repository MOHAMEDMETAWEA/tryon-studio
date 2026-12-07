# Serving path: what a real user-facing service would cost

Written 7 December 2026, for the question "can the site serve the real engine, and
what does each route actually give". Every number is either measured by this
repository or quoted from the provider's own page; the source is named on the row.
Nothing here is an estimate that is not labelled as arithmetic over measured
numbers.

## The measured baseline

| what | measured | source |
| --- | --- | --- |
| FASHN v1.5, 30 steps, 576x768, on a **ZeroGPU** Space (`zero-a10g`), first call | **27.1 s** | `docs/fashn-space-run.log` |
| same, second call, warm | **10.8 s** | same log |
| third call, same minute | refused: "You have exceeded your ZeroGPU runs limit" | same log |
| the same engine through our own code on a free Colab T4 | **403.0 s** (13.4 s/step) | `docs/t4-run-20261207.md` |
| the Space's hardware, from the Hub API | `"hardware":{"current":"zero-a10g"}` | `huggingface.co/api/spaces/fashn-ai/fashn-vton-1.5` |

So the engine is fast enough to serve: **11-27 s per image** on ZeroGPU-class
hardware. The T4 number is a property of that card, not of the model.

## ZeroGPU free tier: real, but a demo, not a service

Quotas, from `huggingface.co/docs/hub/spaces-zerogpu`:

| account tier | GPU quota per day | queue priority |
| --- | --- | --- |
| unauthenticated | 2 minutes | low |
| free account | 5 minutes | medium |
| PRO | 40 minutes (extensible with credits at $1 / 10 min) | highest |

Hosting your own ZeroGPU Space: free personal accounts in good standing (verified
email, **account older than 30 days**) may host up to 2. This account was created
30 November 2026, so it is not eligible before about 30 December.

Quota is charged by the **declared** duration of the GPU function, not the real
runtime. The default is 60 s (`@spaces.GPU(duration=...)`, up to 120 s in the
documented example). That is what the log shows: two renders of 27.1 s and 10.8 s
consumed the whole 2-minute unauthenticated allowance, and the third call was
refused.

Images per day, arithmetic over the quota:

| tier | at the default 60 s declared duration | with the duration set to the real ~30 s |
| --- | --- | --- |
| unauthenticated | 2 | 4 |
| free account | 5 | 10 |
| PRO ($9/month, from `huggingface.co/pro`) | 40 | 80 |

A Space can be called over HTTP (`gradio_client`), so the site *can* call it. But
the quota belongs to the caller: every request our server makes comes from one
account, so the whole site shares 5 images a day. Visitors signing in with their
own account would bring their own quota, which means asking a shopper to log into
Hugging Face to try on a shirt.

## The routes, with what each one costs

| route | capacity | per image | catch |
| --- | --- | --- | --- |
| ZeroGPU, free account | 5 / day | free | demo only, see above |
| ZeroGPU, PRO | 40 min/day ≈ 40 images | free within $9/month | still a personal allowance, not a service |
| **Lightning AI free tier** | **50 GPU hours** | free | new account, no card; free Studio must be restarted every 4 h (`lightning.ai/pricing`) |
| Kaggle | 30 GPU h/week | free | phone-verified accounts only, and no serving endpoint |
| Colab free | session quota | free | no API, 403 s/render measured, sessions refused outright some days |
| **Modal, Starter** | **$30 of free credits per month**, billed per second, scale to zero | **$0.0055** at 20 s on an A10 ($0.000275/s) | needs an account; card requirement not verified |
| HF Spaces hardware, T4 | billed only while running | $0.045 (403 s at $0.40/hr) | T4 is the slow card; $288/month if never slept |
| HF Spaces hardware, A10G | billed only while running | $0.0056 (20 s at $1.00/hr) | set a sleep time or it bills 24/7 |
| RunPod L4 | $0.69/hr | $0.0038 at 20 s | self-managed server |
| Replicate L40S | $3.51/hr | $0.0195 at 20 s | per-second, no idle cost |

Sources for the prices: `huggingface.co/pricing`, `modal.com/pricing`,
`lightning.ai/pricing`, `runpod.io/pricing`, `replicate.com/pricing`. Modal's
$30/month credit is recurring on the Starter plan and Starter has no subscription
fee (`modal.com/docs/guide/billing`); whether it needs a card up front is not
stated on the page and is not verified here.

## What this means for the product

1. **A demo is free today.** ZeroGPU gives 2-5 images a day, which is enough to
   show the engine works and not enough for a shop.
2. **The first real capacity is free too.** Lightning's 50 hours is about 9,000
   renders at 20 s each, which is more than a launch needs, and it costs nothing
   but a new account and a 4-hourly restart.
3. **Paid, the number is small.** At 20 s an image, 1,000 renders cost about
   $5.50 on Modal or $5.60 on HF's A10G hardware. The expensive mistake is leaving
   a GPU Space running with no sleep time: $288/month on T4 for zero renders.
4. **None of this changes the quality work.** The engine's own limits (print
   resolution, the non-commercial parser, licence terms) are in
   `docs/evaluation-fashn.md` and `docs/licences.md`; a faster card does not fix
   them.
