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
| shirt-sleeveless | edges | 86% | 87% | REFUSED | blur | autocrop,cutout:edges,upscale |
| blouse-khaki | grabcut | 84% | 83% | pass | - | autocrop,cutout:grabcut,upscale |
| knit-white | edges | 84% | 84% | pass | - | autocrop,cutout:edges,upscale |
| bodysuit-black | edges | 80% | 80% | pass | - | autocrop,cutout:edges,upscale |
| tee-navy | grabcut | 73% | 75% | pass | - | autocrop,cutout:grabcut |
| shirt-white | grabcut | 74% | 76% | REFUSED | blur | autocrop,cutout:grabcut |
| blazer-camel | grabcut | 80% | 80% | pass | - | autocrop,cutout:grabcut |
| sweatshirt-onmodel | edges | 94% | 94% | pass | - | autocrop,cutout:edges |
| trousers | edges | 90% | 90% | pass | - | autocrop,cutout:edges,upscale |
| dress-slip | edges | 66% | 66% | pass | - | autocrop,cutout:edges,upscale |
| patterned-floral | grabcut | 73% | 72% | pass | - | autocrop,cutout:grabcut,upscale |
| sheer-mesh | edges | 81% | 81% | pass | - | autocrop,cutout:edges,upscale |

## Person gate across degradation levels

| photo | degradation | gate | blocking | warnings | steps | render | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
