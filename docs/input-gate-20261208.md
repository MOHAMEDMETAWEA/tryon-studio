# Input gate and clean-up, measured (8 December 2026)

Produced by `scripts/check_inputs.py`. People are real photographs from the
VITON-HD test split (CC-BY-4.0); each row names the degradation and its strength,
so the table shows the level at which the gate stops accepting a photo.

The rule the gate follows: a photo it cannot use is refused with a reason, not
rendered badly.

## Garment segmentation

| garment | strategy | box coverage before | after clean-up | gate | blocking | steps |
| --- | --- | --- | --- | --- | --- | --- |
| tee-vans | edges | 90% | 91% | pass | - | autocrop,cutout:edges,upscale |
| shirt-sleeveless | edges | 86% | 87% | pass | - | autocrop,cutout:edges,upscale |
| blouse-khaki | grabcut | 84% | 83% | pass | - | autocrop,cutout:grabcut,upscale |
| knit-white | edges | 84% | 84% | pass | - | autocrop,cutout:edges,upscale |
| bodysuit-black | edges | 80% | 80% | pass | - | autocrop,cutout:edges,upscale |
| tee-navy | grabcut | 73% | 75% | pass | - | autocrop,cutout:grabcut |
| shirt-white | grabcut | 74% | 76% | pass | - | autocrop,cutout:grabcut |
| blazer-camel | grabcut | 80% | 80% | pass | - | autocrop,cutout:grabcut |
| sweatshirt-onmodel | edges | 94% | 94% | pass | - | autocrop,cutout:edges |
| trousers | edges | 90% | 90% | pass | - | autocrop,cutout:edges,upscale |
| dress-slip | edges | 66% | 66% | pass | - | autocrop,cutout:edges,upscale |
| patterned-floral | grabcut | 73% | 72% | pass | - | autocrop,cutout:grabcut,upscale |
| sheer-mesh | edges | 81% | 81% | pass | - | autocrop,cutout:edges,upscale |

## Person gate across degradation levels

| photo | degradation | gate | blocking | warnings | steps | render | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |

## 20 degraded real photos: raw versus cleaned up

Two renders per photo on the composite engine: the photo as it arrives, and the same
photo after `prepare_person` (autocrop, upscale, CLAHE lighting).

| photo | degradation | raw render | after clean-up |
| --- | --- | --- | --- |
| viton-00008 | none | pass | pass |
| viton-00008 | blur sigma 2.0 | pass | pass |
| viton-00008 | ISO noise 0.10 | pass | pass |
| viton-00008 | JPEG q30 | pass | pass |
| viton-00254 | none | pass | pass |
| viton-00254 | crop 25% | unverified | pass |
| viton-00254 | dark gamma 0.4 | pass | pass |
| viton-00254 | 240p upscaled | pass | pass |
| viton-00311 | none | pass | pass |
| viton-00311 | busy room | pass | pass |
| viton-00311 | rotate 10 deg | pass | pass |
| viton-00311 | blur sigma 3.0 | pass | pass |
| viton-00095 | none | pass | pass |
| viton-00095 | ISO noise 0.05 | pass | **fail** |
| viton-00095 | JPEG q50 | pass | pass |
| viton-00095 | crop 10% | **fail** | pass |
| viton-00698 | none | pass | pass |
| viton-00698 | bright gamma 2.2 | pass | pass |
| viton-00013 | none | pass | pass |
| viton-00013 | 240p upscaled | pass | pass |

Raw: 18 pass, 1 unverified, 1 fail. After clean-up: 19 pass, 1 fail.

**What this number is, and is not.** It counts the engine's own mechanical check
(the garment landed on the torso, the frame is preserved, the output is not
blurred) on the composite engine. It is not a judgement of whether the picture
looks like a person wearing the garment, and it says nothing about the FASHN
engine, which is not installed here. The clean-up fixes two cases and breaks one:
it moves a cropped photo from unverified to pass, and it takes one noisy photo
from pass to fail. Net +1 of 20, so it stays, with that trade written down rather
than claimed as an improvement across the board.
