# The one-piece set: size, sources, split

Written 15 December 2026. **Nothing collected, nothing trained.** This is the
plan the owner asked for: how big the set is, where every pair comes from, and
where the split lands. Collection starts only after he has read it.

## Why one-pieces first

The measured failure with the most evidence behind it: a black satin slip dress
came back with **torso coverage 0.60**, a short jagged hem, and the person's own
leggings still visible, so it read as a top over leggings (`docs/coverage.md`).
A second, separate failure on the masked path grew sleeve caps that were not on
the garment. Both are visible to a customer in one glance, both are measured
rather than suspected, and one-pieces is the class where the composite engine
cannot help at all.

## Size

**42 pairs: 6 one-piece garments x 7 people.**

Small on purpose. A set that claims to cover a class with a hundred pairs and
cannot say where any of them came from is worth less than 42 that can.

## Where the split lands

Split **by garment, not by row**, so the held-out set contains garments the model
has never seen. A random split of 42 pairs would put the same dress on both sides
and any improvement would be memorisation.

| slice | garments | pairs | used for |
| --- | --- | --- | --- |
| train | 4 | 28 | fitting |
| validation | 1 | 7 | choosing the stopping point, nothing else |
| held-out test | 1 | 7 | the only number reported as the result |

Frozen before training: the three lists of file names are written to
`benchmarks/one-piece-split.json` and committed before any model sees the data.
The held-out slice is measured once, after training, and never used to choose
anything.

## What one pair is

The format is the one in `docs/training-data-matrix.md`: `person`, `garment`,
`category` (`one-pieces`), `garment_type`, `target`, `garment_mask`,
`change_mask`. This set adds three provenance fields per pair, because the point
of the set is that every pair can be defended:

| field | example | why |
| --- | --- | --- |
| `person_source` | `generated:examples/person_generated.png` | proves no real person is in it |
| `garment_source` | `generated:garment_dress_black_flatlay.png` | proves the garment is ours |
| `target_source` | `fashn-vton-1.5, 30 steps, seed 42, our parser shim` | names the model whose licence the target rests on |

## Every pair's source

| element | source | count | licence |
| --- | --- | --- | --- |
| people | AI-generated for this repository, three already in `examples/` (standard man, standard woman, heavyset man) and four generated to the `person` spec (different heights, one with a different skin tone, one in a side pose) | 7 | ours, no real person, no consent question |
| garments | AI-generated one-piece flat-lays on plain backgrounds: slip dress, wrap dress, shirt dress, A-line dress, long-sleeve dress, sleeveless dress | 6 | ours |
| targets | rendered by **FASHN VTON v1.5** through this repository's engine, 30 steps, seed 42, our own parser shim, 576x768 | 42 | weights Apache-2.0; **commercial use of the outputs is unconfirmed** (`docs/licences.md`). No IDM-VTON target appears in this set: those are CC BY-NC-SA and would poison it. |
| masks | derived from each target by diffing against its person image, so they are exact rather than hand-drawn | 42 | ours |

## What it costs in free capacity

- 42 renders. On the shared free ZeroGPU Space the quota is about **5 images a
  day**, so the set takes about **nine days** at that rate, or about **5 hours of
  a free Colab T4** at the measured 434-499 s per image, spread across sessions.
- Training: free capacity only. A full fine-tune of a 972M MMDiT is not honest on
  a free T4; the plan is a **LoRA-style fine-tune at low resolution first**, and if
  that does not fit, a **small hem-and-coverage corrector** trained on the same
  pairs and applied after the render. The corrector is the fallback, not the
  headline: it changes post-processing, not the model, and the numbers will say
  whether that is enough.
- Money: **zero.** Nothing in this plan needs a paid GPU, a dataset purchase or an
  account.

## The three measurements, defined before anything runs

Measured on the held-out 7 pairs, before and after, by the same script:

1. **torso_coverage** — the share of the torso quad the render changed, as
   `pipeline.py` already computes it (`change_stats` over `torso_quad`). Today's
   dress: 0.60.
2. **hem_position** — the lowest garment pixel as a fraction of the person's
   body height, with hip, knee and ankle reference lines from the pose. Today's
   dress: hem above the knee on a garment that should reach mid-calf. Needs a
   small script; it does not exist yet and will be written and fixed before
   collection.
3. **leakage** — the share of the person's *original* garment pixels still visible
   in the render (the leggings showing through). Today: non-zero on the dress.

A result is only a result if all three move on the held-out slice. If they do not,
the report says so and says what the data was missing.

## Licence of the finished set

Usable today for research and evaluation. **Not yet usable commercially**, because
the targets are FASHN outputs and FASHN's output rights are unconfirmed. That is
the one thing a lawyer, not an engineer, has to settle before this set touches a
paid product. No real person's photograph appears anywhere in it.

## Not in this set

Full outfits (the API has one garment slot), other categories, real people,
children, and any image whose provenance cannot be written in the table above.
