---
title: tryon-studio quality engine
emoji: 🧵
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: apache-2.0
short_description: FASHN v1.5 virtual try-on, open weights, honest about limits
hardware: zero-a10g
---

# tryon-studio — the quality engine, on a ZeroGPU Space

This Space runs the real try-on engine (FASHN VTON v1.5, Apache-2.0 weights) on a
ZeroGPU A10G. It is the same engine and the same code as
`github.com/MOHAMEDMETAWEA/tryon-studio`, wrapped in a Gradio app.

## What it does

Two photos in, one image out: a person and a garment, and the person wearing it.
Tops, bottoms and one-piece garments. A flat-lay garment photo or a garment
photographed on a model.

## What it does not do

* No live camera. One sampling step of this model is about 15 seconds on free GPU
  hardware, and a camera needs 200 ms per frame. Any "live" try-on that claims
  otherwise is not running this model.
* No caps, shoes, scarves or bags: the model is conditioned on a torso garment.
* No children: not tested, on purpose.
* One person per photo. A photo with two people gets one of them dressed.

## Honest status

The engine has been measured on a free Colab T4 (about 421 seconds per image at 30
steps) and through FASHN's own Space. This Space's own build has **not** been run
yet: it is prepared to publish when the account that will host it becomes eligible,
and the first thing to do after publishing is render one image and record the time.
`docs/space-deploy.md` in the repository has the checklist.
