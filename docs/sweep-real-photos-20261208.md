# Real-photo sweep (8 December 2026)

Every cell below ran on the `composite` engine, the one that runs on the public demo.
The people are real photographs from the VITON-HD test split (`TryOnVirtual/VITON-HD-TEST`,
CC-BY-4.0). The garment images are either that split's own garment photos or this
repository's example inputs, and each CSV row names its source.

Total cells: **252**.

| outcome | cells |
| --- | --- |
| ran / pass | 190 |
| ran / unverified | 36 |
| ran / fail | 14 |
| error / - | 12 |

`pass` is the engine's own mechanical check: the garment landed on the torso region,
the frame is preserved, the output is not blurred. It is **not** a realism judgement, and
the contact sheets show why: the composite pastes a warped garment over the torso and the
person's own arms and hair show through. It is never presented as a try-on.

## Findings a reader can check

- A white garment on a white background is refused outright: the cut-out covers 4% of the
  garment box against a 20% floor. 12 cells, every one an error.
- The pose with a hand at the chin fails on every garment: the torso estimate is wrong there.
- Trousers fail on the crossed-arms pose and on an upper-body crop.
- The side-leaning pose comes back `unverified` on every garment: the checks had nothing to test.

## Per garment, as-shot cells

| garment | pass | fail | unverified | error |
| --- | --- | --- | --- | --- |
| tee-vans | 10 | 1 | 1 | 0 |
| shirt-sleeveless | 10 | 1 | 1 | 0 |
| blouse-khaki | 10 | 1 | 1 | 0 |
| knit-white | 10 | 1 | 1 | 0 |
| bodysuit-black | 10 | 1 | 1 | 0 |
| tee-navy | 10 | 1 | 1 | 0 |
| shirt-white | 0 | 0 | 0 | 12 |
| blazer-camel | 10 | 1 | 1 | 0 |
| sweatshirt-onmodel | 10 | 1 | 1 | 0 |
| trousers | 8 | 3 | 1 | 0 |
| dress-slip | 10 | 1 | 1 | 0 |
| patterned-floral | 10 | 1 | 1 | 0 |
| sheer-mesh | 10 | 1 | 1 | 0 |

Times: 0.45-0.81 s per cell on a 1-vCPU box. The same cell on the live Render demo took
36.6 s wall, because that instance is a shared free CPU.

Run it with:

```bash
PYTHONPATH=src python3 scripts/sweep_real.py --config sweep.json --out out
```
