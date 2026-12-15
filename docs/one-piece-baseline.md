# The one-piece numbers, before anything is collected

15 December 2026. `scripts/one_piece_metrics.py` was written and run on the two
dress renders this project already has, **before** the first training pair exists,
so the definitions cannot be bent around a result later.

## What the script reports

| render | person | torso_coverage | hem_position | leakage |
| --- | --- | --- | --- | --- |
| masked path, black slip dress (`dress-masked-space-20261214.png`, seed 42) | `/tmp/person-m.png` (the site's Model A) | 0.848 | 0.906 | 0.831 |
| quality engine, black slip dress (`app/gallery-real/dress.png`, FASHN, 445.8 s) | `examples/person_woman_generated.png` | 0.863 | 0.948 | 0.791 |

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
- **leakage**: the share of the garment's span that is not garment-coloured,
  measured from the midpoint of the torso quad down to the garment's own hem. It
  is meant to be the leggings showing through under the slip dress.

## Two bugs the fixing found, and one that is still open

1. **Alignment.** The first version resized the person to the render's size. An
   engine reframes rather than stretches, so the difference covered the whole
   frame and it reported hem 1.0, leakage 0.82 for that reason alone. Fixed by
   using the pipeline's own `crop_to_aspect` first.
2. **A stray pixel is not a hem.** Taking the lowest changed row outright put the
   hem at the floor on both renders. Fixed by requiring the row to be at least 1%
   of the frame width wide.
3. **Leakage does not yet discriminate, and that is open.** It reads 0.831 and
   0.791 on two renders that look visibly different: one dress sits above the
   knee with the leggings showing, the other reaches mid-calf. A number that is
   the same on both is not measuring the difference. The colour tolerance
   (70 summed RGB) is the first suspect, the quad's lower edge the second. This
   gets fixed before the first training render, and the fixed definition is
   recorded here with both renders re-measured.

## What this means for the plan

`torso_coverage` and `hem_position` are usable today: they separate the two
renders and match what the eye sees. `leakage` is not usable yet. No collection
has started, so nothing is blocked except the leakage definition.
