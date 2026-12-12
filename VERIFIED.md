# What is verified, what is not

Last updated: 5 December 2026, on the `main` branch. CI is green on this tree (lint, format, types, tests, CLI smoke test).

This file is the honest scoreboard. If a line here says "not run", it has not
been run, whatever the code looks like.

## Verified, with the command and the result

| Item | Command | Result |
| --- | --- | --- |
| Test suite | `pytest -q` | 24 passed, 0 failed (1.6 s, 1 vCPU) |
| Lint | `ruff check src tests` | All checks passed |
| Format | `ruff format --check src tests` | 19 files already formatted |
| Types | `mypy src/tryon_studio` | Success: no issues found in 14 source files |
| CLI end to end | `tryon-studio --person examples/person_generated.png --garment examples/garment_flatlay_generated.png --category tops --consent --out outputs/` | exit 0, one PNG written, verification passed |
| Baseline speed | same command, timed | 0.48 s per image on 1 vCPU / 2 GB RAM, no GPU |
| Verification catches a no-op | `test_verification_rejects_an_untouched_image` | passes: an unchanged image is rejected |
| Consent gate | `test_cli_refuses_without_consent` | exit code 3, message shown |
| Offline runtime (CPU path) | `pytest tests/test_offline.py` | passes: sockets blocked at process level, full agent loop still produces an image |
| Repo pushed | `git push https://github.com/MOHAMEDMETAWEA/tryon-studio.git main` | branch `main` created |

## Not run yet

| Item | Why | What it needs |
| --- | --- | --- |
| FASHN VTON v1.5 inference, CPU | no machine here has the RAM to load a 2 GB checkpoint (1 vCPU / 2 GB boxes). Run dispatched 21:48 Cairo on a 4 vCPU / 16 GB runner, 8 steps; result pending | collect the artifact and paste the measured time here |
| Offline run of the quality engine | the engine has not run here yet | rerun `scripts/download_weights.py`, then run inference with sockets blocked and confirm |
| FASHN VTON v1.5 inference, GPU | no GPU available | ~8 GB VRAM, or a ZeroGPU Space |
| Real-photo evaluation (before/after with measured similarity) | needs the quality engine first | GPU run, then a fixed evaluation set |
| Web UI | not built | next milestone |

## Known limits

* The CPU baseline is a geometric composite. It does not model sleeves, collars,
  fabric folds or occlusion. It is visibly a composite and is labelled as such
  in the README and in the UI.
* The baseline assumes a plain background for the garment photo. On a busy
  background the cut-out keeps too much, and the verification step is what
  catches the failure.
* Face detection uses OpenCV's Haar cascade, which misses profile and low-light
  faces. When no face is found the torso estimate falls back to a centred
  portrait assumption, and the face-preservation check is skipped rather than
  guessed.
* The quality engine outputs 576x768 px (the size the pipeline returns; the model card says 576x864).
* The bundled FASHN human parser inherits the NVIDIA SegFormer source licence,
  which is not a clean commercial licence. See `docs/licences.md`.
