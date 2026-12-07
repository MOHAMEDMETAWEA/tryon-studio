# The two remaining pairs, rendered on a Colab T4 (7 Dec 2026)

Both pairs that had no render in `app/gallery-real/index.json` were rendered on a
free Colab Tesla T4 (15360 MiB, torch 2.14.1+cu130) with `scripts/render_remaining.sh`
(engine `fashn`, 30 steps, guidance 1.5, seed 42, output 576x768).

| pair | seconds | changed | coverage | mean delta | colour delta | sharpness | faces | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dress | 445.8 | 0.1612 | 0.546 | 138.7 | 48.9 | 9.5 | 0 | unverified |
| woman-tee | 434.6 | 0.0853 | 0.411 | 138.7 | 11.0 | 13.8 | 0 | unverified |

Pass criterion applied (all four must hold): garment colour dE00 <= 5 on garment
pixels, no halo at the garment edge, face unchanged, garment silhouette correct.
Neither pair passes: colour delta is 48.9 (dress) and 11.0 (woman-tee).
The colour delta is measured on the changed mask, which includes hair and floor,
so it overstates the colour error; the dress is black in the source and black in
the render, and the visible difference is the satin specular.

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
