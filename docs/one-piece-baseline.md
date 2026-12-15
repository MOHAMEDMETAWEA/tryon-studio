# The one-piece numbers, before anything is collected

15 December 2026. `scripts/one_piece_metrics.py` was written and run on the two
dress renders this project already has, **before** the first training pair exists,
so the definitions cannot be bent around a result later.

## What the script reports

| render | person | torso_coverage | hem_position |
| --- | --- | --- | --- |
| masked path, black slip dress (`dress-masked-space-20261214.png`, seed 42) | `/tmp/person-m.png` (the site's Model A) | 0.848 | 0.906 |
| quality engine, black slip dress (`app/gallery-real/dress.png`, FASHN, 445.8 s) | `examples/person_woman_generated.png` | 0.863 | 0.948 |

Run it yourself:

```sh
python scripts/one_piece_metrics.py <person> <result> <garment> --json
```

## What each number means, exactly

- **torso_coverage**: the share of the torso quad whose pixels changed by more
  than 10 summed RGB, computed with the same `change_stats` the pipeline uses, on
  the person cropped to the engine's frame with `crop_to_aspect`. This is the
  number `docs/coverage.md` quotes as 0.60 for the dress; the difference is the
  pair, not the definition.
- **hem_position**: the lowest row where the garment's colour covers at least 1%
  of the frame width, as a fraction of the frame height (0 top, 1 bottom). On
  these full-body studio renders the person fills the frame, so the frame and the
  body agree to within a few percent. A pose reference replaces it when the set
  has varied framing.
There is no third number. See below.

## Two bugs the fixing found

1. **Alignment.** The first version resized the person to the render's size. An
   engine reframes rather than stretches, so the difference covered the whole
   frame and it reported hem 1.0, leakage 0.82 for that reason alone. Fixed by
   using the pipeline's own `crop_to_aspect` first.
2. **A stray pixel is not a hem.** Taking the lowest changed row outright put the
   hem at the floor on both renders. Fixed by requiring the row to be at least 1%
   of the frame width wide.

## The third number is withdrawn, and this is why

"Leakage" was meant to be the person's own clothing showing through under the
dress. Three definitions were tried against the same two renders, and none of
them separated renders the eye tells apart immediately: the masked dress sits
above the knee with the jeans showing, the quality-engine dress reaches mid-calf.

| attempt | what it measured | result on the two renders | why it failed |
| --- | --- | --- | --- |
| colour match to the garment, band under the torso quad | share not garment-coloured | 0.831 and 0.791 | a tolerance wide enough to catch a black dress also catches charcoal jeans and shadows: at tolerance 80 the "garment" mask ran from row 40 to row 695, head to floor |
| pixel diff, band below the detected hem | share of the band unchanged | 0.946 and 0.982 | a generative engine re-renders the whole frame, so the diff is not confined to the garment, and the band below the hem is legs in both renders |
| garment's own aspect ratio against the rendered height | short-fall of the garment | ratio 2.05 and 2.20, both clipped to zero | the rendered height is measured from a diff that reaches the floor, so the garment's extent is unknown |

The conclusion is not that the number is hard; it is that **it cannot be measured
without a garment segmentation model**, and a tolerance chosen until two renders
separate is a measurement of the tolerance, not of the render. So the set is
measured on two numbers, not three, until a segmenter is added. That is a
dependency decision, not a coding one.

## What the two numbers actually do

- **hem_position separates the pair**: 0.906 against 0.948, and the eye agrees,
  the masked dress is visibly shorter. This is the number the one-piece result
  will be reported on.
- **torso_coverage does not separate them**: 0.848 against 0.863. It answers "did
  a garment land across the torso", which both renders pass. It is a check, not a
  quality measure, and the plan said it would be one of the three. That was wrong
  and it is corrected here.

## What this means for the plan

One number separates the pair and one does not. The experiment therefore reports
**hem_position as its primary result**, with torso_coverage as a pass/fail check
that the garment landed, and no leakage number until a segmenter exists. No
collection has started, so nothing is blocked by this.
