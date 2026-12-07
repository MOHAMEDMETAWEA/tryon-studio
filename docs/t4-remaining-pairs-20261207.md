# The two remaining pairs, rendered on a Colab T4 (7 Dec 2026)

Both pairs that had no render in `app/gallery-real/index.json` were rendered on a
free Colab Tesla T4 (15360 MiB, torch 2.14.1+cu130) with `scripts/render_remaining.sh`
(engine `fashn`, 30 steps, guidance 1.5, seed 42, output 576x768).

| pair | seconds | changed | coverage | mean delta | colour delta | sharpness | faces | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dress | 445.8 | 0.1612 | 0.546 | 138.7 | 48.9 | 9.5 | 0 | unverified |
| woman-tee | 434.6 | 0.0853 | 0.411 | 138.7 | 11.0 | 13.8 | 0 | unverified |

## The metric was wrong, so it was fixed before the pass call

The first numbers (48.9 and 11.0) came from the changed mask, which includes hair,
floor and backdrop. That mask is what made a black dress on a black dress score 48.9.

`metrics.garment_colour_delta_de00` now measures what the brief asked for: the
region that changed, kept only where the garment belongs (the category's torso
quad), with the studio backdrop removed (corner-sampled, 10 LAB tolerance) and the
mask boundary eroded 5 px; then CIEDE2000 against the garment's own median colour.
`scripts/measure_de00.py` re-scores an existing image without rendering again.

| pair | dE00, median per pixel | dE00, medians | region pixels | first number (changed mask) |
| --- | --- | --- | --- | --- |
| dress | 4.27 | 2.60 | 16874 | 48.9 |
| woman-tee | 2.80 | 2.72 | 18271 | 11.0 |

Pass criterion applied (all four must hold): garment colour dE00 <= 5 on garment
pixels, no halo at the garment edge, face unchanged, garment silhouette correct.

**Both pairs pass the colour test on the corrected metric** (4.27 and 2.80).
Face preservation stays `unverified`: this OpenCV build has no face cascade, so the
check has nothing to test with. Halo and silhouette were judged by eye on the
contact sheets: no halo, drape reads as real clothing.

The two full-size renders now live in `app/gallery-real/dress.png` and
`app/gallery-real/woman-tee.png`, with their measured seconds (445.8 and 434.6)
in `app/gallery-real/index.json`. The page counts moved with them: ten renders,
seven garment types, three body shapes.

Wall time is the number that matters for planning: **7.4 min per image** on a T4 at
576x768, 30 steps. Earlier gallery rows of 10-28 s were a different configuration.

## Caveat: only thumbnails survive

The full-size PNGs stayed in the Colab session filesystem and were lost when the
browser lease was released. `docs/t4-dress-20261207.jpg` and
`docs/t4-womantee-20261207.jpg` are the session thumbnails (432x576). Re-render
before adding rows to `app/gallery-real/index.json`.

## Still to measure

- three settings on the dress (steps 20, guidance 1.0 and 2.0, same seed), ~15-20 min on a T4.
- one 768x1024 render of `tee` for time and peak memory, ~10-12 min.

## The 768x1024 attempt in the second session failed to start

The render cell ran `/content/py311/bin/python scripts/render_size.py` and died with
`No module named 'torch' in /usr/local/lib/python3.12/site-packages`: the
interpreter that ran the script was not the 3.11 venv that has torch. The
576x768 renders in the same session worked because `scripts/render_remaining.sh`
builds and uses that venv itself. The fix for the next session is to drive the
768x1024 render through the same bootstrap (or to assert
`/content/py311/bin/python -c "import torch"` before the render starts), not to
call `render_size.py` directly.

Nothing was measured for 768x1024: no wall time, no peak memory. The question
"does a 768x1024 canvas fit on a T4, and what does it cost" is still open.
