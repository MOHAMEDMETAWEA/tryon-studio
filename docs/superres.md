# Super-resolution on CPU: does it recover fabric, or draw it?

The renders are 576x768. A product page wants 1500+ on the short side, so the
obvious next step is to upscale. This is the test of whether that helps, run on
this machine (1 vCPU, 1 GB RAM, no GPU) with open weights only.

The question is not "does the file get bigger". It is: **does the model recover
fabric detail that is really in the image, or does it draw plausible texture that
is not?** A model that invents texture is worse than useless for a shop, because
the customer sees a weave the garment does not have.

## What was run

`scripts/superres.py`, two open-weight models:

| model | network | params | weights | licence |
| --- | --- | --- | --- | --- |
| `realesr-general-x4v3` | SRVGGNetCompact, 4x | 1.2 M | `realesr-general-x4v3.pth`, 4.9 MB | BSD-3 |
| `RealESRGAN_x4plus` | RRDBNet, 23 blocks, 4x | 16.7 M | `RealESRGAN_x4plus.pth`, 64 MB | BSD-3 |

Both are loaded from their checkpoint by reading the architecture out of the
state dict, so no training framework beyond torch is needed. Inference is tiled
(128 px tiles, 16 px overlap) because this box cannot hold a full frame.

Getting the weights (both BSD-3, from the Real-ESRGAN release page):

```bash
mkdir -p sr-weights && cd sr-weights
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

### Method: the reference test

A super-resolution model cannot be judged on a picture nobody has the truth for.
So the truth is manufactured: take a high-resolution image, throw away three
quarters of its pixels (2x downscale), upscale it back with bicubic and with the
model, and compare **both** against the original.

* **PSNR / SSIM** against the original: is the model closer to the truth than a
  plain resize?
* **Laplacian variance** against the original: did it restore the high-frequency
  energy the downscale destroyed, or overshoot it? Overshooting is the signature
  of invented texture and of sharpening halos.

Inputs are 384x384 crops of the repository's own images, taken from fabric
regions: a person's torso in a knit tee, and a denim trouser flat-lay.

## Results

384x384 crop, LR is 192x192, both models upscale 4x and the result is compared at
384x384. One CPU core.

| crop | method | PSNR (dB) | SSIM | Laplacian var | time |
| --- | --- | --- | --- | --- | --- |
| person torso (knit) | bicubic | **35.34** | **0.9235** | 0.000823 | 0.0 s |
| | x4v3 | 31.87 | 0.8752 | 0.006251 | 1.8 s |
| | x4plus | 33.96 | 0.8831 | 0.004822 | 25.5 s |
| | truth | -- | -- | 0.003858 | -- |
| denim flat-lay | bicubic | **37.02** | **0.9583** | 0.000413 | 0.0 s |
| | x4v3 | 34.78 | 0.9527 | 0.003373 | 1.8 s |
| | x4plus | 34.97 | 0.9471 | 0.003709 | 25.2 s |
| | truth | -- | -- | 0.002128 | -- |

The same pattern held on four 512x512 crops run with x4v3 alone (t-shirt, denim,
satin, person): PSNR 32.1-41.7 against bicubic's 37.7-44.6, so bicubic was closer
to the truth every time, and the Laplacian variance overshot the truth by 1.6x to
7.6x.

**Both models are further from the truth than a plain bicubic resize, and both
add more high-frequency energy than the original has.**

## What it looks like

### Denim, left to right: truth is last

![denim](superres-images/denim-truth-bicubic-x4v3-x4plus.png)

Order: bicubic, x4v3, x4plus, truth. The truth has a fine twill weave across the
whole panel. Bicubic keeps a soft version of it. Both models flatten the flat
areas to a smooth gradient and sharpen the seam, which reads as "cleaner" at a
glance and is less true. x4plus keeps a little more texture near the seam than
x4v3, and rings on the edge.

### A person's torso, left to right: bicubic, x4v3, truth

![torso](superres-images/person-torso-bicubic-superres-truth.png)

The denim at the bottom of the crop is the clear case: bicubic (left) keeps the
weave, the model (middle) smooths it away, the truth (right) has it. The model
also crisps the hem line, which is why its Laplacian variance is higher than the
truth's even though the fabric is smoother: the extra energy is in the edges, not
in the cloth.

### The actual render, upscaled to product size

![render](superres-images/tee-render-bicubic-vs-superres.png)

`app/gallery/tee.png` (576x768) upscaled 4x to 2304x3072 in **19.4 s on one CPU
core**, then reduced to 1500x2000, against a bicubic resize to the same size.
Left bicubic, right the model, magnified 3x. The knit does not appear in either.
The model adds a bright halo along the tee's edge against the background and a
faint vertical banding in the navy. That halo is a defect a customer sees.

## Conclusion

**Super-resolution as available here is not a route to product-page fidelity.**
It produces a bigger file with a softer garment and a glowing edge. It does not
recover the weave, and the high-frequency energy it adds is at the boundaries,
which is where halos live.

What that means for the project:

* The resolution gap (576x768 native against 1500+ for a product page) is still
  open, and is now measured rather than assumed. It stays on the
  [waiting-for-the-laptop](waiting-for-the-laptop.md) list for a GPU run, with a
  different class of model: one trained to preserve texture rather than to
  please the eye, judged by this same reference test before it is used.
* Nothing in the demo should upscale. The page shows the render at its native
  size, which is honest about what the engine produced.
* The reference test itself is reusable: `scripts/superres.py --mode reference`
  takes any weights file of these two families and prints the same numbers, so a
  candidate model can be rejected in about a minute before anyone ships it.

**Caveat on the evidence:** every image here is AI-generated, not a photograph of
a real garment. Real fabric photographs carry finer and more irregular texture,
which is the case where a good model has the most to work with, so a real-product
test could look better than this. It could also look worse: these models were
trained on photographs, and synthetic smoothness is a different failure mode. The
test is cheap to repeat on real images when there are any.

Machine: this container, 1 vCPU, 1 GB RAM, torch 2.14.1+cpu, Python 3.10.
