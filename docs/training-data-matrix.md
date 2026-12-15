# Training data: the coverage matrix

Written 15 December 2026. **No collection and no training has happened, and none
starts until this is read.** This is a document about what a training set would
have to contain, what exists today, and where a rights-clear example of each
class could come from. Where the answer is "nothing", it says nothing.

The one-line state of the lane: **the service has produced evaluation data, not
training data.** Every real image this project owns was made to test a build, and
none of it has been assembled as (input, target) pairs.

## 1. What one training example is

Written so somebody else could label one without asking me.

| field | what it is | format |
| --- | --- | --- |
| `person` | one adult, front-facing, standing, full body visible, plain background, face unoccluded | RGB, 768x1024, JPEG or PNG |
| `garment` | one garment alone, either flat-lay on a plain background or worn by a model, no other garment touching it | RGB, longest side 768 |
| `category` | exactly one of `tops`, `bottoms`, `one-pieces` | enum |
| `garment_type` | `flat-lay` or `model` | enum |
| `target` | the same person in the same pose, same background, same face and body, wearing that garment | RGB, same size as `person`, pixel-aligned |
| `garment_mask` | the pixels of `target` that the garment occupies | 1-bit, same size |
| `change_mask` | the pixels that differ from `person` for the reason of the garment, and nothing else | 1-bit, same size |

The instruction a labeller can follow: *take this person and this garment, and
produce the same photograph with the garment worn; change nothing outside the
garment's region, and make the garment's silhouette, length and sleeves match the
garment in the product photo.*

What the target is there to teach, from failures this build has actually produced:

- **one-piece silhouette**: a black slip dress came back with torso coverage 0.60, a short jagged hem, and the person's own leggings still visible, so it read as a top over leggings (`docs/coverage.md`);
- **sleeve caps on the masked path**: a dress rendered through the masked path grew sleeve caps that were not on the garment (`/downloads/dress-masked-space-20261214.png`, boundary-gate lane);
- **colour drift** on white, black and camel garments, and **pattern registration** drift on complex checks (`docs/coverage.md`);
- **waistband merge** on trousers, where the waistband disappears into the top;
- **soft knit texture** lost at 576x768.

## 2. Classes that matter, against what exists today

### Garments

| class | real examples today | evaluation evidence | training pairs |
| --- | --- | --- | --- |
| t-shirt / top | 1 flat-lay AI-generated | 5 measured pairs, 0.6-5.9 dE | 0 |
| formal shirt | 1 flat-lay AI-generated | measured, collar and placket plausible | 0 |
| sweatshirt | 1 on-model AI-generated | measured, 0.6 dE | 0 |
| blazer / jacket | 1 flat-lay AI-generated | measured, shoulder seam soft | 0 |
| trousers | 1 flat-lay AI-generated | measured, 2.1 dE, loose fit | 0 |
| dress / one-piece | 1 flat-lay AI-generated | measured, silhouette fails | 0 |
| full outfit (top + bottom) | 0 | not run: the API has one garment slot | 0 |
| caps, scarves, shoes, bags | 0 | not run: no category exists | 0 |

### Bodies

| class | real examples today | training pairs |
| --- | --- | --- |
| adult man, standard build | 1 AI-generated | 0 |
| adult woman, standard build | 1 AI-generated | 0 |
| heavyset man | 1 AI-generated (evaluation render only) | 0 |
| plus-size woman | 0 | 0 |
| elderly | 0 | 0 |
| short / tall | 0 | 0 |
| side pose, seated, crossed arms, wheelchair | 0 | 0 |
| children | 0, and excluded by policy, not by gap | 0 |

### Conditions and backgrounds

| class | real examples today | training pairs |
| --- | --- | --- |
| plain studio background, even light | all of them | 0 |
| busy background | 0 | 0 |
| low light / phone-quality | 0 | 0 |
| dark skin with a light garment, very light skin with a white garment | 0 | 0 |

### Failure modes already seen (each one is a target class, not a bug list)

| failure | seen | a training pair that would teach the fix |
| --- | --- | --- |
| one-piece silhouette / hem | yes, measured | 0 |
| sleeve caps added by the masked path | yes, screenshot | 0 |
| white garment on white background refused (cut-out 4% of box) | yes, by the composite engine | 0 |
| colour drift, white / black / camel | yes | 0 |
| pattern registration on complex checks | yes | 0 |

**Real training pairs in existence today: zero, for every row.**

## 3. Where a rights-clear example could come from

| source | covers | verdict |
| --- | --- | --- |
| **Our own renders** of AI-generated people and garments (`examples/`, the gallery pairs) | every garment class the engine can dress, at whatever body and background we generate | **Possible, with one caveat.** The person and the garment are ours (generated for this repo, no real person, no consent question). The *target* is produced by a model: targets rendered by **FASHN VTON v1.5** rest on Apache-2.0 weights whose commercial use of outputs is unconfirmed; targets rendered by **IDM-VTON** are **non-commercial** (CC BY-NC-SA 4.0) and cannot be used in a commercial model. So the only clean path is targets from a model whose licence allows it. |
| **Demo pairs** (the ten gallery renders) | tops, bottoms, one-pieces on three bodies | Same caveat as above. These are evaluation images today; they would become training pairs only under the model licence that produced them. |
| **CC0 clothing set** (agrigorev, Kaggle) | garment images only, no people | **Yes, for garment inputs.** No person, no consent question. Does not supply bodies or targets. |
| **Pexels** (used for the boundary-gate calibration photos) | real people, real garments, varied backgrounds | **Inputs and evaluation: yes. Training targets: no.** The licence allows free commercial use of the photo, but using an identifiable person's photograph to train a generative model puts their likeness into the model's outputs. That is a consent question the licence does not answer. |
| **Unsplash** | same | Same verdict. The licence also forbids compiling images to build a competing service. |
| **VITON-HD** | 16k person-garment pairs, the standard benchmark | **No.** CC BY-NC 4.0, non-commercial. |
| **Dress Code** | 53k pairs, 79 categories | **No.** Not released to private companies, institutional email and a signed agreement required. |
| **fitvto-100k** | pairs with garment detail | **No.** CC BY-NC-ND 4.0: no derivatives, and a trained model is a derivative use. |
| **Fashionpedia** | garment attributes and segmentation annotations | **Annotations only.** The annotations are CC BY 4.0; the photographs are Flickr images under their own licences, so the annotations cannot carry the images. |
| **Caps, scarves, shoes, bags, full outfits** | nothing | **Nothing.** No rights-clear source exists for these classes today, and the engine has no slot for them anyway. |
| **Children** | nothing | **Nothing**, by policy. |

## 4. Licence verdicts, with where each was read

| source | licence as written | URL | read |
| --- | --- | --- | --- |
| VITON-HD | "Creative Commons BY-NC 4.0 ... use, redistribute, and adapt the material for non-commercial purposes" | https://github.com/shadow2496/VITON-HD | 15 Dec 2026 |
| Dress Code | "The dataset will not be released to private companies", institutional email, signed release agreement | https://github.com/aimagelab/dress-code | 15 Dec 2026 |
| fitvto-100k | CC BY-NC-ND 4.0 (no derivatives) | https://huggingface.co/datasets/Yuanhao-Harry-Wang/fitvto-100k | 14 Dec 2026 |
| Unsplash | "All images can be downloaded and used for free - Commercial and non-commercial purposes"; restrictions on compiling images to replicate a service | https://unsplash.com/license | 15 Dec 2026 |
| Pexels | free to use, no attribution required; restrictions on selling unaltered copies, implying endorsement, and using identifiable people in a bad light | https://www.pexels.com/license/ | 14 Dec 2026 (page is script-rendered; re-read failed today) |
| Clothing dataset (agrigorev) | CC0 1.0 | https://www.kaggle.com/datasets/agrigorev/clothing-dataset-full | 14 Dec 2026 |
| Fashionpedia | annotations CC BY 4.0; images remain under their own Flickr licences | https://fashionpedia.github.io/home/Fashionpedia_download.html | 14 Dec 2026 |
| FASHN VTON v1.5 | Apache-2.0 weights; the bundled human parser is non-commercial and is replaced by our own shim; outputs' commercial use unconfirmed | https://huggingface.co/fashn-ai/fashn-vton-1.5 | 15 Dec 2026 |
| IDM-VTON | CC BY-NC-SA 4.0 | https://huggingface.co/api/models/yisol/IDM-VTON | 7 Dec 2026 |

## 5. The tension, written down rather than resolved by padding

The owner's instruction is that nothing that exists in the world should be
missing from the training data, and also that nothing is claimed until it is
measured. Those pull against each other here, and this is where the pull is
recorded:

- **A matrix can only list classes somebody has named.** Classes nobody has named
  yet are not "covered" and not "missing"; they are unknown. This document names
  the ones this build has actually met, in code, in renders and in failures.
- **Rows are counted, not dropped.** Every row above states zero where it is zero,
  including the ones that make the project look smaller.
- **A non-commercial dataset is not a substitute.** Where the only source is
  research-only (VITON-HD, Dress Code, fitvto-100k, IDM-VTON outputs), the row
  says nothing available rather than filling the gap with data that cannot be
  used.
- **Nothing here is a claim about quality.** No model has been trained, so no
  number in this document is an improvement.

## 6. What would make a class collectable (no action taken)

1. **Consented captures of real people**: the owner's own body, and any other
   adult who signs a release, photographed to the `person` spec above. This is
   the only route to real bodies, and it is the one that needs his time, not
   money.
2. **AI-generated people** for pose, body and background variety, which carry no
   consent question at all.
3. **CC0 garments** for garment inputs, and his own photographs of garments he
   owns.
4. **Targets from a model whose licence allows commercial use of outputs**, which
   today means FASHN VTON v1.5 with our own parser, and not IDM-VTON.

Which of those to start with is a decision for him, and this document does not
take it.
