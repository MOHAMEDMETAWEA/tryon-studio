# Live preview, implemented and measured (8 December 2026)

The live page is `app/live.html`, served at `/live` by the same API. It is a
**preview**: the garment is fitted to the frame with the composite engine's own
geometry, the cut-out is computed once per garment and cached server-side, and
verification is skipped because a moving frame has nothing stable to verify.

The button beside it, «صوّر بجودة», sends the frame the visitor chooses to `/tryon`,
which runs the quality engine. That split is the whole design: geometry for the
camera, diffusion for the still.

## Measured in a real browser

`scripts/measure_live.py` starts the API, opens `/live` in Chrome, feeds a real
photograph as the frame source, then repeats with the fake camera device, and reads
the page's own counters.

| source | frames | frames per second | last frame |
| --- | --- | --- | --- |
| real photograph (VITON-HD, 768x1024, downscaled to 512) | 78 over 12 s | **6.6** | 148 ms |
| camera device (Chrome fake device) | 80 over 8 s | **6.5** | - |

Garment preparation in the same run: strategy `edges`, coverage 90%.

On one vCPU. A server with more cores will be faster, and that is a prediction, not
a measurement: nothing here was run on the deployed host.

## What 6.6 frames per second means

It is a preview you can aim, not a mirror. The earlier target of 10-15 fps was not
reached on this machine and is not claimed. The honest sentence for a user is
"preview at about 7 frames a second, and the quality render is a still".

## What the preview is not

It is the composite: a garment pasted over the torso with the person's own arms and
hair in front of it. The page says so twice, in Arabic and English, above the fold.
`docs/hard-cases-20261208.md` lists the four cases where it fails outright.

The screenshot from the measured run is `docs/live-preview-20261208.png`.
