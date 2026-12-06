# Coverage: what has actually been run, and what has not

A brand asks one question before anything else: which garments, on which people,
and what happens when it breaks. This is the answer as of 2026-12-06, written as
a table of what exists, what has been tested, and what the test showed. A gap is
written as a gap.

Every number here comes from the six renders in `app/gallery/` measured with the
corrected colour metric (`docs/benchmarks.md` section 3) and from my own eyes on
those six images. Nothing below was inferred from the model card.

## Garment types

| garment | supported in code | tested | result | gap |
| --- | --- | --- | --- | --- |
| t-shirt / top | yes (`tops`) | yes, flat-lay | reads as worn: sleeves and neckline follow the body, 5.9 dE | soft knit texture is flat at 576x768 |
| formal shirt | yes (`tops`) | yes, flat-lay | reads as worn: collar and placket plausible, 2.3 dE | sleeve hems render flat; cuffs are not modelled |
| sweatshirt | yes (`tops`) | yes, on-model | reads as worn, cuffs and hem land, 0.6 dE | none seen |
| blazer / jacket | yes (`tops`) | yes, flat-lay | reads as worn, lapels and buttons land, 5.4 dE | the shoulder seam is soft; a real jacket's structure is not reproduced |
| trousers | yes (`bottoms`) | yes, flat-lay | colour lands, 2.1 dE over the leg region | fit is loose and the waistband merges into the top |
| dress (slip) | yes (`one-pieces`) | yes, flat-lay | colour lands, 1.1 dE over garment pixels | the silhouette is wrong: the hem is short and jagged and the person's own leggings still show, so it reads as a top over leggings |
| full outfit (top and bottom in one request) | **no**: `Category` has one garment slot per request | no | not run | the engine cannot be asked for two garments |
| caps, scarves, shoes, bags | **no**: no category exists for them | no | not run | FASHN VTON is a torso garment model; this needs a different conditioning path |

The `composite` engine, which is what runs on the public demo, has one extra
limit found by running it: **a white garment on a white or pale background cannot
be separated**, so the formal-shirt pair is refused with its own error (cut-out
covers 4% of the box against a 20% floor). `fashn` handles that pair.

## People

| person | tested | result | gap |
| --- | --- | --- | --- |
| adult man, front, full body | yes, 5 pairs | works; the body is preserved and the face is unchanged | one person only |
| adult woman, front, full body | yes, 1 pair (dress) | works for colour; the garment silhouette fails as above | one person only |
| child | no | not run | needs a policy decision first: the market bar (Google's own try-on) is 18+, and generating minors in garments is a risk, not just a test gap |
| plus size, tall, short | no | not run | the torso estimate is a fixed quad scaled to the silhouette, so this is the case most likely to break silently |
| elderly | no | not run | as above |
| side pose, crossed arms, seated, wheelchair | no | not run | the torso quad assumes a frontal standing figure |
| dark skin with a light garment, very light skin with a white garment | no | not run | the two mask failures already found are both low-contrast cases, so this is the next place to look |

**Every person in this repository is AI-generated.** No real photograph of a real
person has been through this pipeline, so "works on a person" means "works on
these two generated bodies" and nothing stronger.

## Input conditions

| condition | tested | result |
| --- | --- | --- |
| plain studio background, flat-lay garment | yes | works |
| garment shot on a model | yes (sweatshirt) | works |
| white garment on white background | yes | `composite` refuses it and says why; `fashn` handles it |
| phone photo straight from a camera (HEIC) | no | the service rejects it with a readable message; no HEIC has been run through it |
| photo larger than 1600 px | yes, in tests | shrunk to the service limit, not rejected |
| two people in frame, busy background, cropped body | no | not run |

## What this table means

Of the six garment types a shop would ask for first, five run and four look
right. The two failures are specific and named: the slip dress's silhouette and
the trousers' fit. Everything about people beyond one adult man and one adult
woman is untested, and the two mask failures already found both come from
low-contrast pairs, which is where the untested person cases are most likely to
fail too.

The next honest step is not more garment types. It is one real photograph and one
plus-size subject, because those are the two places where the current design
assumptions (frontal standing adult, plain background, colour contrast) have
never been tested at all.
