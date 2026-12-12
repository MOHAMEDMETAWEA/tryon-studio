# The flat-frame guard, and why it is load-bearing

12 December 2026. Two defects were fixed in `preprocess.garment_cutout` that day. This
file records the second one because its guard looks like a defensive no-op and is not.

## What broke

`garment_cutout` used one strategy, a border-colour distance in LAB. A white garment on a
white background cuts out at **4.4%** of the garment box against the engine's 20% floor, so
the engine refused a photograph a shop actually sends. The fix retries with the input
gate's fuller strategy set (alpha, a tight border colour, otsu, edges, GrabCut) and keeps
the better mask. On `examples/garment_formal_shirt_generated.png` that takes the same
garment from **0.044 to 0.889** coverage.

## What the fix broke, and how it was found

The fuller set includes GrabCut. On a frame with **no structure at all** - a single colour,
zero contrast - GrabCut has no edge to converge on and does not terminate in reasonable
time. Measured on a flat 600x600 frame filled with `(250, 250, 250)`, through
`run_tryon(engine_name="composite")`: **over 100 seconds, no result, no error.** A hang is
worse than a wrong image: the caller gets nothing and no message.

The test `test_composite_refuses_a_frame_with_no_garment_in_it` caught it, because the
engine stopped raising `EngineFailed` for that input.

## The guard

```python
FLAT_FRAME_STD = 2.0  # below this colour spread the frame has nothing to segment
...
if _box_coverage(mask) < CUTOUT_FALLBACK_COVERAGE and float(np.std(rgb)) >= FLAT_FRAME_STD:
    # retry with the fuller strategy set
```

**Do not remove it as redundant.** It is the only thing that distinguishes "a garment I
cannot see" from "a frame with no garment in it". Without it the fallback runs GrabCut on a
featureless image and the request hangs.

## The two cases, measured after the guard

| input | before | after |
| --- | --- | --- |
| flat frame, one colour, zero contrast | hung over 100 s | `EngineFailed` in **0.07 s**, same message as before |
| white shirt on a white card | 0.044 coverage, refused | **0.889 coverage**, dressed |

The second row is the commercially important one: white garments on white backgrounds are
the commonest thing in a clothing catalogue, and refusing them was refusing the catalogue.
