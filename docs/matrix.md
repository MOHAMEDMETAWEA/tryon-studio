# The coverage matrix

The owner's requirement is not "test it a bit": every garment, every body, every
condition, with the failures shown rather than hidden. This is how that is
organised so it can be counted instead of described.

## Shape

`benchmarks/matrix.json` is the matrix. `scripts/matrix.py` runs it.

| Axis | Contents |
| --- | --- |
| Garments | 6 we hold an image for: navy tee, white formal shirt, charcoal trousers, black slip dress, camel blazer, olive sweatshirt (on-model). Plus 5 rows that stay in the count as **missing** because the engine has no slot for them: cap, scarf, shoes, bag, and a tee-plus-trousers full outfit. |
| Subjects | 2 AI-generated photographs, 48 drawn mannequins (12 bodies x 4 poses: front, three-quarter, side, seated), and 7 **missing** real-photo rows: the owner's own front, side, low-light and busy-background shots, plus a plus-size woman, a deep-skin-tone subject and an elderly subject, each needing a licensed photo with consent. |
| Conditions | 10: as-shot, low-light, phone-quality, busy-background, side-pose, three-quarter, seated, hijab, glasses, long hair over the garment. |
| Excluded | Images of children. Policy and brand safety. Garments sized for children remain supported as inputs. |

**3000 cells per engine** (6 x 50 x 10). The missing rows are counted, not
dropped: a matrix that quietly removes its hardest rows is a lie about coverage.

## What a cell records

One row per cell: engine, steps, seconds, output size, whether the mechanical
verifier passed, the failure text when it did not, and the measured metrics
(garment coverage, mean delta, changed fraction, sharpness, faces before and
after, output short side). A contact sheet - person, garment, result - is written
for every cell that fails, so a human can look at the failure instead of trusting
a number.

## What has run so far

The composite engine, on this machine, at 8 steps:

| | |
| --- | --- |
| Cells run | 140 of 3000 |
| Passed verification | 120 |
| Failed verification | 20 |
| Failure text | all 20 are "garment did not land on the torso": change 0.02-0.05, coverage 0.03-0.06 |
| Where they failed | 4 each on as-shot, low-light, phone-quality, busy-background, side-pose |

That pattern is the composite engine doing what it says on the tin: when the
subject's torso estimate lands somewhere unexpected - a sheared side pose, a
patterned background - it warps the garment into a small patch instead of across
the chest, and the verifier catches it. It is a real failure mode of the
baseline, recorded with images, not a metric artefact.

These cells say nothing about realism. The composite engine is a geometric
baseline; the drawn mannequins are drawn. Both are labelled as such in every row.

## Running it

```bash
python scripts/make_matrix_assets.py --out benchmarks/subjects   # the drawn subjects
python scripts/matrix.py --build                                 # write the matrix file
python scripts/matrix.py --engine composite --out benchmarks/matrix-composite
python scripts/matrix.py --engine fashn --only-photo-subjects --limit 12 --steps 8
```

Subsets: `--garment-ids`, `--subject-ids`, `--condition-ids`. Contact sheets:
`--sheets failures` (default), `all`, `none`.

## What the rest costs

Measured basis: 468 s per cell at 30 steps on a free T4, 125 s per cell at 8 steps.
3000 cells is therefore about 104 GPU-hours at 8 steps and 390 at 30 steps. At
live RunPod prices (checked 6 December 2026): ~$93-218 for the 8-step sweep and
~$347-816 for the 30-step sweep, depending on the card. Details and sources in
`docs/camera-latency.md`.

## What is missing before this matrix means what the owner wants it to mean

1. **Real photos.** Every realism and identity row needs a real person's photo
   with recorded consent. The owner's own photos cover one subject; plus-size,
   deep skin tone and elderly subjects need licensed images.
2. **Garment slots.** Caps, scarves, shoes, bags and full outfits need a model
   that accepts them, not a test row that skips them.
3. **A human verdict per cell.** The metrics catch broken output; drape, fit and
   "would a brand ship this" need eyes on the contact sheet, recorded in the row.
4. **The FASHN column.** The quality engine has not been run across the matrix at
   all. That is the paid-GPU item above.
