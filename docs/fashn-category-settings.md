# Per-category settings for FASHN VTON v1.5

Which inference mode to use, per garment category, with the evidence for each
choice. Established 2026-12-13 on the pinned commit
`194a30deb69ebf9acc445a13a8695a0d85aa16ea`.

## The rule

| category | `segmentation_free` | status |
| --- | --- | --- |
| `tops` | `True` (maskless) | established: the six-cell run, every top worn correctly |
| `one-pieces` | `False` (masked) on our cell | the A/B below removes the jeans; see the counterexample before treating this as the model's behaviour |
| `bottoms` | untested | trousers masked is the next cell; do not publish a bottoms setting before it runs |

The two categories we have run need opposite modes on the same person image, so a
single global setting is wrong at the call site.

## Evidence: one variable, one cell

Same person image, same garment image, same seed (42), same 8 steps, same
576x768 output, same session. Only `segmentation_free` differs.

| arm | `segmentation_free` | seconds | jeans under the hem |
| --- | --- | --- | --- |
| maskless | `True` | 117.5 | present, plainly visible from the hem to the shoes |
| masked | `False` | 115.3 | gone; bare legs, socks and shoes kept |

Images: `evaluation-images/dress-black-8steps-maskless.jpg` and
`evaluation-images/dress-black-8steps-masked.jpg`.

The maskless arm reproduces the defect recorded in the twelve-step dress cell of
the six-cell run, so it is not a one-off on this input.

## What this does not say: a clean one-piece render exists

The live demo serves a black slip dress rendered by the same FASHN v1.5 at 30
steps on a different person image, and it has no jeans under the hem - the
garment ends where the garment ends. So maskless one-pieces do not always keep
the lower body: on our cell they do, at 8 and at 12 steps, and at 30 steps on
another input they do not.

That leaves two variables untested - step count and the person image - and it
means the honest statement is narrower than "one-pieces need masked mode":

- On our person image, maskless keeps the jeans and masked removes them.
- Masked removes them at a visible cost to the drape.
- Something else (steps, the input, or both) can also remove them, and until
  that is isolated, masked is a fix for this input, not a rule for the model.

The experiment that would settle it: the same cell at 30 steps, maskless, on the
same person image. If the jeans go, the mode was never the cause and the rule
above should be withdrawn rather than patched.

## Why the mode decides this

In `src/fashn_vton/preprocessing/agnostic.py`, `create_clothing_agnostic_image()`
returns the person image untouched the moment `disable_masking` is set, and
`pipeline.py` passes `disable_masking=segmentation_free`. Maskless inference
therefore hands the model the photograph with the person's own clothing still in
it, and the only signal that the lower body is in scope is the category label.
For `one-pieces` that signal is not enough, so the jeans survive under the dress.

With masking on, `one-pieces` maps to full body coverage: the person's existing
garments plus arms, torso and legs are masked out and only the identity regions
are preserved. The jeans are removed from the input before sampling, so there is
nothing left for the model to keep.

## What masked one-pieces cost

Masked mode fixes the legs and stiffens the garment. In the masked render the
dress hangs straighter with a boxier hem; the maskless render has the softer
A-line. That matches the model card, which describes maskless mode as the one
for "better body preservation and unconstrained garment volume".

Consequence for the product: a shopper comparing a render with the garment photo
will see the stiffened shape, so a demo built on masked one-pieces misrepresents
the garment. The honest shape is a per-category setting in the buyer surface,
not one global mode chosen for the demo's convenience. The surface already needs
the category to call the engine, so exposing the mode alongside it costs one
field.

## Next measurement to build

The model re-renders the whole frame, so a frame-diff placement metric - the
shoulder band fill and span used for the composite engine - measures
re-rendering, not placement: on these renders every pixel of the person changes,
and the band figures land at 0.92-0.98 for every garment regardless of fit.

A placement check for this engine has to identify the garment region first, by
segmentation or garment-region matching, and measure that region rather than the
set of changed pixels. Until that exists, placement on this path is scored by
eye and no band or span number should be published for it.

## Timings, with their conditions

| cell | steps | seconds | session |
| --- | --- | --- | --- |
| dress-black, maskless | 8 | 117.5 | this A/B, human parser loaded, cold GPU |
| dress-black, masked | 8 | 115.3 | this A/B, same session |
| tee-navy | 8 | 104.2 | earlier session, different run |
| six cells, 12 steps each | 12 | 171.2-172.9 | the six-cell session |

The 104.2 s figure comes from a different session and is not evidence that the
dress costs 13 s more than the tee. Compare numbers only within a session.
