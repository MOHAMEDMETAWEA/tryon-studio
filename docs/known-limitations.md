# Known limitations

Things that are true of this build, measured rather than suspected. They are
written down so nobody meets them as a surprise later. None of them is a bug to
fix in this pass.

## The garment classifier's own guess is not trustworthy

Measured 11 December 2026 against the deployed app.

A formal white shirt photographed on a model was analysed as category
`bottoms` (cut-out 643x977) before the request's own category was applied. The
request carried `category=tops`, so the render was correct. The classifier's
guess alone would have been wrong, on a plain, well-lit, front-facing garment
photo.

Consequence: the category travels with every request and is never inferred from
the photo. Anything that calls this app without sending a category is guessing.

## The shared GPU is a queue, not a resource we control

One render is 28 to 40 seconds of engine time when the Space is free. When it is
not, the request comes back with the Space's own words ("No GPU was available
after 60s Retry later", or a quota message that states its own retry time).
That is the upstream queue, not this app.

Consequence: the page cannot promise a render on demand, and it says so. When
the GPU does not answer, the page offers the CPU composite rather than failing.

## Upper body only

IDM-VTON is an upper-body model. Trousers come back as a jacket and a dress as a
camisole, both measured on 9 December 2026 and both kept as evidence. The app
refuses nothing silently: the category is stated on every result.
