# What the CPU composite can and cannot do

The live demo runs the composite engine. It is a warp-and-blend baseline, not a
generative model, and this page is the honest line between what it now gets right
and what it cannot do at all. Written 6 December 2026, after the shape work.

## Placement is anchored on the body, not on a fixed trapezoid

Every landmark is a ratio of face-box height below the chin (shoulder 0.55, waist
3.1, crotch 4.6, knee 6.5, ankle 8.9). The face is the one landmark the CPU path
finds reliably; everything else is an estimate with a visible error bar.

Trousers are placed as two bands with the garment's own crotch row, detected from
the cut-out (0.343 of its height on the example pair), pinned to the body's
crotch. On `examples/person_generated.png` the placement went from 622-1094 px to
622-1342 px: the cuffs reach the ankle instead of stopping at the calf, the seat
keeps the garment's own proportions instead of being squeezed flat, and the
person's own jeans no longer show below the hem. Before and after:
`docs/composite-limits/trousers-placement.png`.

A one-piece runs from the shoulder to the knee. Tops keep the placement they
already had, because those renders already landed.

The warp is one continuous row-wise map, so the two trouser bands join without the
seam that two separate perspective warps leave across both legs.

## Lighting is transferred, folds are not

The fabric is multiplied by the person's own low-frequency light (Gaussian sigma
45 px, ratio clipped to 0.88-1.12), so a flat-lay stops carrying its own studio
light onto the body. The garment's folds still come from the flat-lay and do not
bend where the body bends. That needs a generative model.

## What it cannot do: remove the garment the person is already wearing

A composite pastes over what is there. Under a one-piece the person's own top
stays visible at the shoulders, so a slip dress reads as a slip dress over a
t-shirt. The obvious fix - repaint that fabric with the person's own skin tone -
was built and measured, and it does not hold up: it reads as a nude t-shirt, and
the t-shirt's own collar line stays at the neck where the fill meets real skin.
`docs/composite-limits/own-top-skin-fill.png` is the attempt, side by side with
the white t-shirt it replaced. The switch is `CompositeEngine(remove_own_top=True)`,
off by default.

## The edge bleed, and a guard that was measuring the artefact

A cut-out carries its own background colour on its antialiased rim, which shows as
a pale outline around the garment. `postprocess.bleed_edges` pushes the interior
colour outward instead of shrinking the garment, and it works - it is off by
default for a reason worth writing down. With the bleed on, the output's Laplacian
sharpness on the synthetic API test frame drops from 7.41 to 3.45, under the
pipeline's flat-output floor of 5.0, and the composite is refused. The rim was
carrying a large share of the local contrast at the garment's edge, so part of
what the guard called sharpness was the artefact itself. Fixing that means
changing the guard, which is a separate change from changing the bleed.
