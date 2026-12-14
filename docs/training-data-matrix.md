# Training data: what we may use, and where the holes are

Written 2026-12-14. Every licence line below was read on the source's own page that
day and the URL is recorded with it. A source whose terms could not be read is
marked **unverified** and is not counted as usable, which is the same rule the
garment corpus follows.

The question for each source is not "is this good data" but "may this be used in a
product someone pays for". Research-only licences are excluded no matter how good
the data is.

## The shape of the problem

A try-on model needs **pairs**: a photograph of a person, and the same garment as a
flat product shot, where the two are known to correspond. That pairing is what makes
a try-on dataset different from a clothing catalogue or a photo library, and it is
the thing that is scarce under a commercial licence.

| what a pair needs | sources that exist | rights-clear under a commercial licence |
| --- | --- | --- |
| garment images, flat or on-model | many | yes, several (below) |
| person photographs, full body | many | yes, with conditions (below) |
| **the two together, known to correspond** | the academic try-on datasets | **none verified** |

Every large paired try-on dataset found is non-commercial: VITON-HD is
Attribution-NonCommercial 4.0, Dress Code is non-commercial academic only with no
redistribution of alterations, and the Hugging Face mirror of a 100k-pair set
(`fitvto-100k`) is CC BY-NC-ND 4.0. Those are excluded, not deferred.

So the honest statement is: **there is no rights-clear paired try-on corpus we can
buy, download or cite.** Pairs have to be constructed, licensed or commissioned.

## Garment categories against rights-clear data

Categories are the ones the harness already uses. "Garment images" means product
shots we could train a garment encoder on; "pairs" means a person wearing that
garment plus the garment shot.

| category | garment images, rights-clear | person photos, rights-clear | pairs, rights-clear |
| --- | --- | --- | --- |
| tops | yes - CC0 clothing dataset (5,000 images, 20 classes) | yes, with conditions | **none verified** |
| bottoms | yes - same set covers trousers and skirts | yes, with conditions | **none verified** |
| one-pieces | partial - dresses are thin in CC0 sets | yes, with conditions | **none verified** |
| outerwear | yes - jackets and coats in the same set | yes, with conditions | **none verified** |
| caps, scarves, shoes, bags | partial | yes, with conditions | **none verified** |
| full outfit (top and bottom in one request) | not a category the engine has | - | **none, and no engine slot** |

The CC0 clothing set is real but it is a *classification* set: 5,000 images, 20
classes, garments on white, no people and no pairs. It can train a garment
understanding head. It cannot train try-on on its own.

## Body types and conditions against rights-clear person data

The person axis is where the product's coverage claims actually live, because the
dress finding showed the person image changes the outcome on its own.

| subject row | rights-clear photograph | status |
| --- | --- | --- |
| adult man, front, full body | yes - Pexels and Unsplash both permit commercial use | available |
| adult woman, front, full body | yes - same | available |
| plus size | yes - same | available |
| tall, short | yes - same | available |
| deep skin tone | yes - same | available |
| elderly | yes - same | available |
| side pose, seated, crossed arms, wheelchair | yes - same | available, not yet collected |
| child | **no** | excluded by policy: the market bar for try-on is 18+ |
| a real customer's own photo | no, by definition | the customer's own consent is the licence |

Two conditions attach to the stock-photo route and they are not small:

- Pexels and Unsplash licence the *photograph* for commercial use, with no
  attribution required. They do not say anything about training a model on the
  person's face, and the people in those photographs have not consented to that.
  For evaluation renders shown to a customer that is a defensible use; for
  training a commercial model it is a risk a lawyer should look at, not a risk to
  wave through because the licence says "commercial".
- The alternative that removes the question is a person we generated ourselves,
  with a model whose output terms allow commercial use. We already have those: the
  gallery people are AI-generated. Their consent is not in question because there
  is nobody to consent.

| condition (the harness's ten) | rights-clear source | status |
| --- | --- | --- |
| as-shot, low-light, phone-quality, busy-background | stock photography | available |
| side-pose, three-quarter, seated | stock photography, needs searching per pose | available, thin |
| hijab, glasses, long hair over the garment | stock photography, needs searching per case | available, thin |
| any condition on an AI-generated person | our own generation | available, needs a generation run |

## Sources, with the licence line for each

| source | what it is | licence as read today | usable in a paid product |
| --- | --- | --- | --- |
| `agrigorev/clothing-dataset-full` (Kaggle, mirrored on GitHub) | 5,000 garment images, 20 classes, white background | CC0 1.0; the page states commercial use is allowed - https://www.kaggle.com/datasets/agrigorev/clothing-dataset-full | yes |
| Pexels | stock photography, people and garments | free for commercial use, no attribution required, identifiable people may not be shown in a bad light - https://www.pexels.com/license/ | yes for photographs; model training on the people is a separate question, see above |
| Unsplash | stock photography | free for commercial and non-commercial use, no permission needed - https://unsplash.com/license | same as Pexels |
| VITON-HD | 11,647 pairs, the standard try-on benchmark | Attribution-NonCommercial 4.0, NeStyle Inc. - https://raw.githubusercontent.com/shadow2496/VITON-HD/main/LICENSE | **no** |
| Dress Code (Yoox Net-a-Porter) | 53,795 pairs across categories | non-commercial academic research only, no altered redistribution, revocable - https://raw.githubusercontent.com/aimagelab/dress-code/main/LICENCE | **no** |
| `fitvto-100k` (Hugging Face) | ~100k pairs with body measurements | CC BY-NC-ND 4.0 - https://huggingface.co/datasets/Yuanhao-Harry-Wang/fitvto-100k | **no** |
| Fashionpedia | garment segmentation and attributes over Flickr photos | annotations CC BY 4.0; the photographs carry their own Flickr licences, per image - https://fashionpedia.github.io/home/data_license.html | annotations yes; images only where the individual photo's licence allows |
| VTBench | a human-evaluation benchmark of generated images | not training data | n/a |
| Open Images | general images with boxes and masks | **unverified today** - the licence page did not render | excluded until read |

## What this leaves, and it is the whole decision

1. **Synthetic pairing on rights-clear parts.** CC0 garments plus people we
   generate, composited into pairs by the engine we already have. Rights are clean
   end to end. The pairs are not photographs of real garments on real people, and a
   model trained on them inherits whatever the compositor gets wrong. This is the
   route that needs no permission from anyone.
2. **Licensed brand photography.** A brand's own product and on-model shots, under
   a written licence that names model training. The only route to real pairs, and
   it needs a commercial conversation rather than a download.
3. **Commissioned shoots.** The most expensive and the cleanest: our own garments on
   our own paid models with signed releases.

Nothing else is available, and saying so is the deliverable.

## Collection rules for whenever collection starts

- **Deduplicate on content, not on filename**: perceptual hash on the garment image
  plus a check that no two pairs share a person.
- **Frozen split before training**: a split file committed before the first training
  run, keyed by person, so a person never appears in both train and test. A split
  chosen after seeing results is not a split.
- **One row per image with its source and licence**, so any training run can be
  traced back to what it was allowed to use.
- **No child images.** Policy, not preference.
- **Every claim about coverage cites a cell in this matrix**, the same way the eval
  matrix does.

## Holes this document admits

- No rights-clear paired data exists, so a model trained today is trained on
  constructed pairs, and its accuracy on real garments on real people is unproven
  by construction.
- The person axis is stocked from stock photography whose model-training status is
  a legal question, or from generated people whose realism is bounded by the
  generator.
- One-pieces and dresses are thin in CC0 garment sets, and they are the category
  where the product currently refuses to sell.
- The conditions axis (low light, side pose, seated) is where the composite engine
  already fails in a repeatable way, and it is the thinnest part of any rights-clear
  person collection.
