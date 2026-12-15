# Where this runs, and where it runs if that fails

Two origins, same repository, same branch, same commands. One is the address
people are given; the other is the one to point at when the first does not
answer.

| | Address | What it is |
| --- | --- | --- |
| Primary | https://tryon-studio-q9g3.onrender.com | Render free web service `tryon-studio`, Oregon. The address the portfolio links to. |
| Fallback | https://tryon-studio-b.onrender.com | Render free web service `tryon-studio-b`, Oregon, created 15 Dec 2026. Same build and start commands, same free plan, no card. |

Both sleep when idle: the first request after a quiet spell takes up to a
minute, and the page says so.

## What each origin can do

- **Composite engine (CPU baseline):** both origins. Measured on the fallback on
  15 Dec 2026: 12.3 s of engine time, 55.8 s end to end on a cold instance, five
  mechanical checks ok (`sane_size`, `garment_applied`, `frame_preserved`,
  `not_blurred`, `face_preserved`).
- **IDM-VTON (diffusion, shared free GPU):** the primary carries an `HF_TOKEN`
  and calls the Space; the fallback has no token, so an IDM-VTON request there
  answers with the busy sample and says the visitor's photos were not processed.
  That is the honest answer from an origin that cannot reach the model.

## How to check an origin is alive

```sh
curl -s https://tryon-studio-q9g3.onrender.com/health
curl -s https://tryon-studio-b.onrender.com/health
```

Both answer `{"ok":true,...,"commit":"<sha>","branch":"main"}`. The `commit`
field is how you tell which build an origin is serving.

## The portfolio, for the same reason

| | Address | State on 15 Dec 2026 |
| --- | --- | --- |
| Primary | https://mohamed-mostafa-metawea.vercel.app | Vercel, serves `main`, current. |
| Second deployment | https://mohamedmoustafaportfolio.netlify.app | Netlify, same repo, answers 200 but serves an older build; not tracking `main`, so not yet a fallback. |

There is no custom domain, so there is no automatic failover at one address: the
fallback is a second URL that works when the first does not. Health-checked DNS
failover needs a domain and a paid DNS service; neither exists here.
