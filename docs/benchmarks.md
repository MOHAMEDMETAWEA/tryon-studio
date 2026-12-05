# Benchmarks

Measured, not estimated. Anything not yet measured is marked as such.

## CPU baseline (`composite`)

| Machine | Image size | Time |
| --- | --- | --- |
| 1 vCPU, 2 GB RAM, no GPU | 1086x1448 person, 1254x1254 garment | 0.48 s |

Run: `tryon-studio --person ... --garment ... --category tops --consent`

## Quality engine (`fashn`)

| Machine | Steps | Time |
| --- | --- | --- |
| CPU, 4 vCPU (GitHub Actions) | 30 | not measured yet |
| GPU, ~8 GB VRAM | 30 | not measured yet; the model card documents ~5 s on an H100 |

The CPU figure is the one that decides whether a free demo is possible. It will
be measured by the `generate-samples` workflow and pasted here.
