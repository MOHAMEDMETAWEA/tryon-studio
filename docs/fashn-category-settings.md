# Per-category settings for FASHN VTON v1.5

Which inference mode to use, per garment category, with the evidence for each
choice. Established 2026-12-13 on the pinned commit
`194a30deb69ebf9acc445a13a8695a0d85aa16ea`; the cause of the dress defect was
isolated on 2026-12-14.

## The rule

| category | `segmentation_free` | status |
| --- | --- | --- |
| `tops` | `True` (maskless) | established: the six-cell run, every top worn correctly |
| `one-pieces` | `False` (masked) | on our person image maskless keeps the lower body at 8 and at 30 steps and masked removes it; maskless was clean on another person image at 30 steps, so the mode is a safeguard rather than a law |
| `bottoms` | untested | trousers masked is the next cell; do not publish a bottoms setting before it runs |

Masking is a property of the category, not a choice at the call site. A caller
that forgets it gets the person's own jeans under the dress, and nothing in the
output says so. Set it where the category is known, and default `one-pieces` to
masked rather than trusting each caller to pass it.

## Why the mode decides this

In `src/fashn_vton/preprocessing/agnostic.py`, `create_clothing_agnostic_image()`
returns the person image untouched the moment `disable_masking` is set, and
`pipeline.py` passes `disable_masking=segmentation_free`. So maskless inference
hands the model the photograph exactly as it arrived: in the dress cell that is
a man in a grey tee, dark jeans and white trainers, dumped from the run as
`docs/evaluation-images/ca-input-one-pieces.jpg`. The model is then asked to put
a dress on a person who is wearing jeans, and it does - over the jeans. The only
thing marking the lower body as in scope is the category label, and for
`one-pieces` that label is not enough.

With masking on, `one-pieces` maps to full body coverage: the person's existing
garments plus arms, torso and legs are masked out and only the identity regions
are preserved. The jeans are gone from the input before sampling starts, so
there is nothing left for the model to keep. That is the whole mechanism for this input; it is
not a prompt problem and not a limit of the model.

## Evidence: one variable at a time

Same person image, same garment image, same seed (42), same 576x768 output,
same session for the first two rows. Only `segmentation_free` differs.

| arm | `segmentation_free` | steps | seconds | jeans under the hem |
| --- | --- | --- | --- | --- |
| maskless | `True` | 8 | 117.5 | present, plainly visible from the hem to the shoes |
| masked | `False` | 8 | 115.3 | gone; bare legs, socks and shoes kept |
| maskless | `True` | 30 | 383.6 | still present |

Images: `docs/evaluation-images/dress-black-8steps-maskless.jpg`,
`docs/evaluation-images/dress-black-8steps-masked.jpg`,
`docs/evaluation-images/dress-30steps-maskless.jpg`.

The 30-step maskless cell is the one that closes the question. It was run in a
fresh Colab notebook on a free T4, a different session from the 8-step pair, so
its timing is not comparable to theirs - but the picture is: four times the
steps, and the jeans are still there. Step count is not the variable, so the
mode is.

## The clean live render is a counterexample to the mode alone

The gallery's dress (`app/gallery-real/dress.png`, 445.8 s) was a free Colab T4 run
on the parser-free path, which is maskless, at 30 steps, on a different person
image - `docs/render-provenance-20261208.md` records the machine and the path. It
has no jeans under the hem. Our 30-step maskless cell on our own person image
keeps them.

Same mode, same step count, same pinned commit, different person: the mode alone
does not decide the outcome. What the three cells plus the gallery render say
together is narrower and more useful than "the mask is the cause":

- On our person image, maskless keeps the jeans at 8 and at 30 steps.
- On our person image, masked removes them.
- On the gallery's person image, maskless at 30 steps was clean.

So the variable the mode interacts with is the person image, and how much of the
lower body the model treats as in scope. Masking is the setting that does not
depend on getting the person image right, which is why the rule above sets
one-pieces to masked. That is a safeguard for the inputs we control, not a
statement about what the model always does. Any claim that maskless one-pieces
always keep the lower body is wrong, and the gallery render is the evidence
against it.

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

## Coverage: one clean render is not a category

Masked one-pieces is clean on one person, one garment, one seed. Before the
category opens on evidence it needs the same cell across a dress, a skirt and a
long coat, on three different body types, one of them short enough that the legs
below the hem carry the render. Nine cells, and the count of clean ones is the
claim.

The body-type axis is not decoration: the gallery render above is the proof that
the person image changes the outcome on its own. Until that run exists, `tops`
stays the only category reported as covered.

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
| dress-black, maskless | 30 | 383.6 | fresh Colab notebook, free T4, 12.69 s/it |
| tee-navy | 8 | 104.2 | earlier session, different run |
| six cells, 12 steps each | 12 | 171.2-172.9 | the six-cell session |

The 104.2 s figure comes from a different session and is not evidence that the
dress costs 13 s more than the tee. Compare numbers only within a session.
