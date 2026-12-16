# Serving the page statically so a cold start cannot look like a dead site

## The problem, measured

The free web service stops after fifteen minutes without traffic. Waking it took
38 s and 53 s in the keep-alive workflow's own runs, and 52 s on a real visit. A
recruiter who opens the portfolio link on a phone during one of those windows sees
a blank screen and closes it.

The keep-alive workflow in this repository (`.github/workflows/keepalive.yml`,
every ten minutes) does not prevent this. GitHub fired it six times in five days:
12 Dec 15:04Z, 13 Dec 05:55Z, 13 Dec 21:06Z, 14 Dec 09:29Z, 15 Dec 06:59Z,
16 Dec 02:54Z. The repository is private and the account is on the free plan,
where scheduled workflows are throttled far below the requested cadence.

## What to do instead

Serve the page from a static site, which never sleeps, and let only the try-it box
wait on the API. The page's JavaScript already posts to `/tryon` and reads
`/engines` as relative paths, so proxying those two paths to the API needs no
change to the page and no CORS header on the API.

## The steps, once

1. In the Render dashboard: **New > Static Site**, same repository, branch `main`.
2. Build command: `python scripts/build_static.py`
3. Publish directory: `_site`
4. Add two rewrite rules (Redirects/Rewrites tab). A rewrite, not a redirect: the
   browser must keep the same origin.

   | Source | Destination | Action |
   | --- | --- | --- |
   | `/tryon` | `https://tryon-studio-q9g3.onrender.com/tryon` | Rewrite |
   | `/engines` | `https://tryon-studio-q9g3.onrender.com/engines` | Rewrite |

   Render's docs: "Destination can be either a path or a full, publicly accessible
   URL." Rules cannot be applied to the domain root, which is fine: the root is
   the static `index.html`.
5. Point the portfolio link at the static site, not at the web service.

## What the visitor gets

The page, the gallery and the measured numbers arrive immediately. Pressing the
try-it button still waits for the sleeping service, and the page already says so
in the words it uses for a sleeping instance: "Waking the free instance. It sleeps
when nobody is using it, so the first request can take up to a minute." The
difference between "this site is dead" and "this site is waking up" is the whole
point of the change.

## What this does not fix

The try-it itself still takes a cold start plus a render. Only the owned engine on
a real GPU host changes that, and the free ZeroGPU Space for it opens on
2026-12-30T12:34Z (`space/app.py`, not published yet).
