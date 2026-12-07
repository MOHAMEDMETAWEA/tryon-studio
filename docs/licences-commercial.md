# Can this be sold? The licence of every try-on model we could use

Written 7 December 2026 for the owner's question: he wants to sell the service, so
any model whose licence forbids commercial use ends the project at the hobby line.
Every licence below is quoted from the model's own repository (its `LICENSE` file or
the licence line in its model card), not from an article about it. Costs are
arithmetic over measured times and the provider's own price list.

## The table

| model | licence, as the repository writes it | commercial? | cost per image | quality on our pairs |
| --- | --- | --- | --- | --- |
| **FASHN VTON v1.5** (weights) | model card front matter: `license: apache-2.0`; README: "This model is released under the Apache-2.0 License." Dependencies listed there: "DWPose (Apache-2.0)", "YOLOX (Apache-2.0)", "FASHN Human Parser (License)" — a separate licence, and that one is the non-commercial SegFormer (see `docs/licences.md`) | **yes**, once the parser is replaced. Our own parser shim is already in place and a T4 run logs "Skipping the human parser" | self-hosted: **$0.0055** at 20 s on an A10-class card ($0.000275/s, Modal); **$0.045** on a T4 at 403 s ($0.40/h) | **measured**: 8 renders, 3 of 6 pairs pass every counting criterion, the dress silhouette fails, print floor (1500+) fails |
| **FASHN API** (their hosted service) | not a model licence: a paid API under FASHN's terms. Their pricing page: "Most tools start at 1 credit per image"; top-ups "Top up whenever you need more at $0.075/credit"; new accounts get "10 complimentary credits" | **yes**, it is a commercial service | **$0.075-0.095** per image (1 credit; $19/month buys 200) | same model family, so the same quality; **not measured through their API by us** |
| **Leffa** | model card front matter: `license: mit`. It is built on SDXL (CreativeML OpenRAIL++-M) and DINOv2 (Apache-2.0), so those terms travel with it | **yes**: MIT, subject to the base model's OpenRAIL use restrictions | self-hosted: the README claims "generating an image in 6 seconds (on A100)" — at $0.000608/s that is **$0.0036**; their claim, not our measurement | **not measured**. No GPU today, so it is a candidate, not a result |
| OOTDiffusion | `LICENSE`, first line: "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International" | **no** | irrelevant | not measured |
| StableVITON | the repository has **no** `LICENSE` file and GitHub reports `"license": null` | **no** — with no licence there is no grant to use it at all | irrelevant | not measured |
| IDM-VTON | model card: `license: cc-by-nc-sa-4.0` | **no** | irrelevant | rendered once on a free Space before its quota refused; not a licence option |
| CatVTON | model card: `license: cc-by-nc-sa-4.0` | **no** | irrelevant | not measured |
| Google Doppl | not available: Google's own help page says "On April 30, 2026, Doppl will stop working, and the app will be removed from the App Store and Google Play Store." There is no public API | **no** | not sold | not applicable |

Sources: `huggingface.co/fashn-ai/fashn-vton-1.5/raw/main/README.md`,
`fashn.ai/pricing`, `huggingface.co/franciszzj/Leffa/raw/main/README.md`,
`raw.githubusercontent.com/levihsu/OOTDiffusion/main/LICENSE`,
`api.github.com/repos/rlawjdghek/StableVITON`,
`huggingface.co/api/models/yisol/IDM-VTON`,
`huggingface.co/api/models/zhengchong/CatVTON`,
`support.google.com/labs/answer/16537062`.

## The one line that matters

**There is a commercially usable path, and it is the engine we already run.** FASHN
VTON v1.5's weights are Apache-2.0, and the only non-commercial piece in that
pipeline, the human parser, is the piece we already replaced with our own shim. The
second commercial option is Leffa (MIT), unmeasured. Everything else the open-weight
world offers for try-on — OOTDiffusion, StableVITON, IDM-VTON, CatVTON — is
non-commercial or unlicensed, so none of them can sit behind a paid product.

That makes the licence question smaller than it looked: the model is not the
blocker. What remains between this and a paid product is quality and serving cost,
both already measured in `docs/benchmarks.md` and `docs/service-path.md`, and the
print floor: 576x768 is below the 1500+ a product page needs.

## What would still need a lawyer, not an engineer

* FASHN's Apache-2.0 covers the weights. Their **hosted API** is a service contract,
  not a licence, and its terms are the ones to read before reselling it.
* Leffa inherits SDXL's OpenRAIL terms, which allow commercial use but attach
  use-based restrictions. That is a contract question, not a technical one.
* Our own parser shim removes the SegFormer dependency; if it is ever swapped back
  for FASHN's parser, the non-commercial licence returns with it.
