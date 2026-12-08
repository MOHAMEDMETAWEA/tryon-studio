# Clean-up, and twenty people (8 December 2026)

Produced by `scripts/measure_prep_and_people.py`.

## Does the clean-up help? Same photo, raw and prepared

| photo | degradation | raw: status / torso coverage / delta / sharpness | prepared | steps |
| --- | --- | --- | --- | --- |
| viton-00008 | blur 3.0 | pass / 0.803 / 175 / 412 | pass / 0.806 / 169 / 401 | lighting |
| viton-00008 | noise 0.1 | pass / 0.881 / 177 / 4247 | pass / 0.935 / 171 / 21006 | lighting |
| viton-00008 | lowres 240.0 | pass / 0.807 / 175 / 422 | pass / 0.811 / 170 / 416 | lighting |
| viton-00008 | gamma 0.4 | pass / 0.831 / 152 / 546 | pass / 0.828 / 140 / 542 | lighting |
| viton-00008 | crop 0.25 | unverified / 0.858 / 115 / 639 | pass / 0.848 / 153 / 277 | upscale,lighting |
| viton-00008 | busy 1.0 | pass / 0.836 / 130 / 753 | pass / 0.837 / 138 / 919 | lighting |

## Twenty different people

One garment (VITON-HD cloth 00035_00, tops, flat-lay), each photograph as it is.

| # | photo | status | torso coverage | seconds |
| --- | --- | --- | --- | --- |
| 1 | image_00006_00.jpg | unverified | 0.776 | 0.74 |
| 2 | image_00008_00.jpg | pass | 0.823 | 0.93 |
| 3 | image_00013_00.jpg | pass | 0.811 | 0.93 |
| 4 | image_00017_00.jpg | pass | 0.803 | 0.99 |
| 5 | image_00034_00.jpg | pass | 0.807 | 0.95 |
| 6 | image_00035_00.jpg | pass | 0.695 | 1.00 |
| 7 | image_00055_00.jpg | pass | 0.813 | 1.32 |
| 8 | image_00057_00.jpg | pass | 0.783 | 1.22 |
| 9 | image_00064_00.jpg | pass | 0.777 | 1.13 |
| 10 | image_00067_00.jpg | pass | 0.807 | 1.10 |
| 11 | image_00069_00.jpg | pass | 0.825 | 0.95 |
| 12 | image_00071_00.jpg | pass | 0.798 | 0.98 |
| 13 | image_00074_00.jpg | pass | 0.808 | 1.35 |
| 14 | image_00075_00.jpg | pass | 0.797 | 1.54 |
| 15 | image_00084_00.jpg | pass | 0.796 | 0.91 |
| 16 | image_00094_00.jpg | pass | 0.809 | 1.11 |
| 17 | image_00095_00.jpg | pass | 0.843 | 1.64 |
| 18 | image_00096_00.jpg | pass | 0.812 | 1.21 |
| 19 | image_00110_00.jpg | pass | 0.805 | 1.43 |
| 20 | image_00112_00.jpg | pass | 0.809 | 1.02 |

**19 of 20 passed the engine's mechanical check.**

