# How the shipped try-on features actually work

Checked 5 December 2026. Everything below is from a primary source (the brand's
own announcement, terms, or help centre) unless marked otherwise. Where the
model behind a feature is not public, this says so instead of guessing.

The point of this file is to hold our own output to the standard the market has
already set, and to be concrete about which of their techniques we can reproduce
with open weights on the hardware we have.

## What shipped, and what it runs on

### Zara Try-on (Inditex) — live since mid-December 2025

Primary sources: Inditex FY2025 results (1 Feb 2025 – 31 Jan 2026) and Zara's
own AI terms for the feature.

* "Zara Try-on permits a more seamless experience for our customers by
  generating images through artificial intelligence. It is an AI-based virtual
  fitting system that allows customers to create a synthetic avatar from their
  own photos and generate images of that avatar wearing real products.
  Currently deployed in 43 markets with over 7 million sessions, it operates
  exclusively on Zara.com."
  — Inditex, Full Year 2025 results, p. 196-200.
* The avatar is built from a selfie plus a full-body photo. Zara's terms say the
  face and body may be "slightly modified by the AI tool… such as the lighting,
  hair styling and posture", and that the feature is "not a virtual fitting room
  nor a reliable representation of proportions, colour, size nor fit".
* The model behind it is not disclosed. What is disclosed is the shape of the
  product: a persistent personal avatar, then product-on-avatar generation,
  rather than re-rendering the shopper's own photo per garment.

### ASOS Virtual Try-On — live since 17 February 2026, with AIUTA

Primary sources: ASOS plc press release, ASOS customer help page, AIUTA's own
write-up.

* Hybrid: the customer either uploads their own photo or picks one of several
  "AI generated virtual models" with "a range of body types, heights, and skin
  tones".
* About 10,000 products at launch, iOS app, select UK and US customers first.
* "Each experience loads in just 4–7 seconds, well ahead of typical industry
  solutions." — ASOS press release. That is the speed bar.
* ASOS states the tool "won't show your exact body shape, proportions, colour,
  or size", and that it "may make small adjustments (like lighting or posture)".
* ASOS says it did not supply human model photography to train the system, only
  style guidelines; the third-party provider (AIUTA) trains its own model.
* AIUTA's write-up frames try-on as infrastructure: catalogue scale, peak
  traffic, global audiences, strict latency.

### Google Shopping apparel try-on — since June 2023, extended since

Primary sources: Google blog posts (June 2023, September 2024, May 2025) and the
Merchant Center help page.

* The original product: garment photos from merchant feeds rendered onto a set of
  real, professionally photographed models from XXS to XXXL.
* Technique, in Google's own description: "a pair of images: one of a garment and
  another of a person. Each image is sent to its own neural network (a U-net) and
  shares information with each other in a process called 'cross-attention'". A
  diffusion model, not warping. Google explicitly frames the older approach as
  the thing that fails: geometric warping "never quite hit the mark".
* Training data: pairs of the same person wearing the same garment in different
  poses, taken from the Shopping Graph, then "millions of random image pairs".
* Categories: women's tops at launch (Anthropologie, LOFT, H&M, Everlane), dresses
  added September 2024, shoes in 2024; May 2025 added trying garments on your own
  photo for "billions of apparel listings" across shirts, pants, skirts, dresses
  and shoes, powered by "a new custom image generation model for fashion".
* Merchant requirements, which are a good proxy for what any of these models
  needs from an input garment image: at least 512×512, ideally 1024+; one garment
  only; the whole garment; on a front-facing model or mannequin, or flat; no
  accessories covering it; sleeves down, hoods down, zips closed, tops untucked.

### Google Doppl — June 2025 to April 2026

* A Google Labs experiment: a digital version of you, outfits uploaded from
  anywhere, and AI-generated video of you wearing them.
* Shut down on 30 April 2026; Google's own note says the capability moved into
  Search and Shopping. Treat it as evidence of where the technology is heading
  (video, any-source garment photos), not as a live competitor.

### Walmart — Zeekit, since 2022

Primary source: Walmart's own announcement.

* Bought Zeekit, launched "Choose My Model" (garments on a range of models) and
  then "Be Your Own Model" (garments on the customer's photo).
* Technique: Walmart describes "algorithms and intricate machine learning
  models – techniques originally utilized in developing highly accurate
  topographic maps", and contrasts itself with experiences that "lay a photo of
  an item on top of another image". This is the sophisticated descendant of
  geometric warping: body-topography mapping plus warping and blending, not
  diffusion. It is the closest shipped relative of our CPU baseline.

### H&M — digital twins of models, since July 2025

* H&M's generative AI work is campaign imagery: digital twins of real, paid
  models, dressed digitally, with the model's involvement and consent.
* It is not a shopper-facing try-on. The relevant lesson for us is the consent
  and licensing model, not the rendering.

### Zalando

* Zalando's public work is a virtual fitting room and AI size advice, with body
  data processed on-device for privacy. No public model disclosure.

## What this means for the standard we are held to

1. Every shipped feature of this kind is a diffusion or learned image model, not
   a paste. Google says so directly, and treats warping as the failure mode.
2. The customer-facing bar is speed: 4–7 seconds per try-on (ASOS), "within
   moments" (Google). Our CPU numbers are three orders of magnitude away; only a
   GPU closes that.
3. The quality bar the brands themselves commit to is lower than a fashion
   photographer's: both Zara and ASOS publish that the image is guidance, not a
   reliable representation of fit, colour or size. A brand-grade deliverable for
   us has to beat that disclaimer, not hide behind it.
4. Two product shapes exist: garment-on-standard-model (Google's original
   product, and the catalogue use case) and garment-on-your-photo (Zara, ASOS,
   Google 2025, Walmart). Our pipeline is the second shape; the first is easier
   and is what a brand would ask for first.
5. Garment input rules are consistent across the industry and match what we
   already assume: one garment, whole garment, plain background, flat or
   front-facing model, ≥512 px, ideally ≥1024 px.

## What we can reproduce with open weights

| Their technique | Open-weight equivalent we can run | Where we are |
| --- | --- | --- |
| Diffusion try-on conditioned on garment + person images with cross-attention | FASHN VTON v1.5 (Apache-2.0), same architecture family as the published approach | wired, measured on CPU in `docs/benchmarks.md` |
| Garment-on-standard-model catalogue imagery | same engine, with a generated or licensed model instead of a shopper photo | supported by the request shape; not yet a product surface |
| Personal avatar reused across garments | our pipeline is stateless per request; an avatar store is a product feature, not a model feature | not built |
| Video try-on (Doppl) | none that runs on our hardware today | not built |
| Topography warp + blend (Walmart/Zeekit) | our `composite` engine is the naive version of this; a real one needs body-surface estimation | not built |

## Where we fall short, stated plainly

Measured, from `docs/benchmarks.md` and `docs/evaluation-fashn.md`.

**Against Google's catalogue bar**

| criterion | Google (published images) | us (FASHN VTON v1.5, CPU, 8 steps) |
| --- | --- | --- |
| is the garment worn | yes, across 40+ bodies and poses | yes: 6 of 6 pairs read as worn, 3 pass every counting criterion |
| print and pattern fidelity | undistorted across bodies | not yet tested on a printed garment; plain garments only so far |
| fabric texture | visible weave and sheen | lost on wool (jacket fails texture), thin on cotton at 576x768 |
| colour accuracy | consistent across models | drift on white, black and camel garments (LAB delta 16-37 against a 15 limit) |
| drape and folds | folds follow each body and pose | plausible on tee, shirt, trousers and sweatshirt; the dress renders too short |
| edges and halo | none visible | none visible; no paste step exists |
| body integrity | face, hair, hands intact | face SSIM 0.98+, skin SSIM 0.90+ on every pair |
| resolution | catalogue resolution | 576x768, below the 1500+ a product page needs |
| bodies and poses | dozens of body types, arms crossed, hands on hips | one body per person image, one standing pose, tested on two generated people |
| latency | seconds | 12.5 minutes on CPU |

**What that means.** The architecture is the same class as the bar: a diffusion
model conditioned on garment and person, not a warp. What we do not have is
catalogue resolution, a printed-garment test, body and pose variety, and
seconds-level latency. Those are the four gaps, in that order, and none of them
is architectural.

**Where we are ahead of nothing and behind nothing.** We are not claiming a win
against any shipped product. We are claiming an honest, reproducible pipeline
that renders a person wearing a garment from open weights, with a measurement
sheet that says where it holds and where it does not.

## How the interface works, screen by screen

Checked 6 December 2026, from each product's own help pages. The market has
settled into four interface shapes. Our pipeline is only one of them.

### Shape A — garment on your photo, one product at a time

**Google Shopping** (support.google.com/googleshopping/answer/16253678): search
for a top, bottom or dress → tap the product → "Try it on" → upload a photo →
image is generated → save or share. The photo is stored so it does not have to be
uploaded again, and can be replaced or deleted. Rules Google publishes for the
photo: full body or selfie, one person, good light, clean background, hands
visible and out of pockets, fitted clothing; no children, no sitting, no shots
from far away. Gates: 18+, logged in, 18 countries, Search history and
personalised recommendations on. Categories: tops, bottoms, dresses. Excluded:
lingerie, swimwear, accessories, and sponsored listings. In the US a selfie can
be turned into a standing "digital version of you" with Nano Banana, and you can
enter your usual size to improve body shape accuracy.

**ASOS** (asos.com customer care, Feb 2026): open a product in the iOS app → tap
Virtual Try-On → either upload your own photo or pick one of the AI virtual
models, which cover "a range of body types, heights, and skin tones" → preview.
Gates and limits: 16+, ~10,000 products, selected UK and US users. The photo
stays on the device for 28 days, the provider keeps images 24 hours, and the
result is for private use only.

**ChatGPT** (Oct 2026): a "Try On" button on eligible listings, selfie in, image
out. Walmart fashion was involved from launch.

**Taobao**: upload a portrait, try apparel, and build multi-garment outfits in the
app.

### Shape B — build an avatar once, then dress it

**Zara** (marketing4ecommerce, Mar 2026): app only → product → "Try On" → a
generative-AI notice and disclaimer → build an avatar from a face photo and a
full-body photo → the avatar renders in the products you pick, and it moves and
changes pose. Single garments or a combined outfit. Live in 43 markets, 7m+
sessions by March 2026.

**Zalando**: a 3D avatar from height, weight and gender, with a fit heatmap;
piloted for selected jeans.

**Bershka** (3DLook): front and side photo build a 3D body map, then fit advice
and a size recommendation rather than an image.

### Shape C — pick a model, upload nothing

**Walmart** "Choose My Model" (Mar 2022): 50 models, then "Be Your Own Model"
with a shopper photo, 270,000+ items at launch. **Google's** original product
(2023) was this shape: merchant garments rendered on real models from XXS to
XXXL. **Gap** piloted five virtual body types in 2017.

### Shape D — live camera (AR)

Almost entirely footwear and in-store screens: Amazon "Virtual Try-On for Shoes"
(iOS, 2022), Gucci Ace sneakers, GOAT, Pull&Bear, Massimo Dutti, JD Sports
tracksuits (2026 trial), Tesco F&F in-store screen (AIUTA, Sep 2026), Aza Fashions
in-store screens, Snapchat lenses for American Eagle and Farfetch. Real-time
camera try-on shows how a product looks, not how it fits, and the 2026 list
(renderedfits.com, updated 1 Dec 2026) still finds no live camera apparel try-on
at image quality.

## Coverage: what you can try on, and on whom

| product | categories | body it lands on | people covered |
| --- | --- | --- | --- |
| Google Shopping | tops, bottoms, dresses, shoes; no lingerie, swimwear, accessories | your photo, a selfie-derived body, or Google's real models XXS-XXXL | 18+, 18 countries, one person per photo, no children |
| Zara Try-On | apparel in the app, single items and combined outfits | your avatar (selfie + full body) | 43 markets; avatar age and size not published |
| ASOS | ~10,000 products, women's and men's ranges | your photo or an AI model with varied body type, height, skin tone | 16+, iOS, select UK and US users |
| Walmart | 270,000+ items | your photo or one of 50 models | US; model sizes not published |
| Zalando | selected jeans (pilot) | 3D avatar from height, weight, gender | 25 markets, pilot |
| ChatGPT | eligible listings, clothing and accessories | your selfie | rolling out globally from Oct 2026 |
| Taobao | apparel, multi-garment outfits | your portrait | China |

Two things stand out. First, **nobody lets a shopper try a garment on a child**;
Google bans photos of children outright and both Google and ASOS set an age gate.
Second, **every one of these products stores or reuses the shopper's photo or
avatar**; a per-request upload with nothing remembered, which is what our API
does today, is the exception rather than the norm.

## What our interface has to do, given the above

Derived from the table, not invented:

1. **One upload, reused.** Keep the person image for the session at minimum, with
   an explicit delete. Google and ASOS both found re-uploading per product bad
   enough to solve.
2. **A category selector that gates the engine.** Google ships tops, bottoms and
   dresses only and hides the button elsewhere. Our engine has measured strengths
   per category (`docs/benchmarks.md`), so the UI should show the category and the
   engine's record for it, not pretend they are equal.
3. **Upload guidance as part of the flow**, not a docs page: full body, one
   person, good light, clean background, hands visible, fitted clothing.
4. **An age gate and a consent line** before any render. 18+ for Google, 16+ for
   ASOS; we already require an explicit `consent` flag in the request contract.
5. **Save and share on the result.** Every product above ends there; ours ends at
   a file.
6. **A model choice for people who will not upload a photo.** ASOS and Walmart
   both ship it, and it is the cheaper half of the catalogue use case.
7. **Live camera is out of scope for now, and the market agrees.** Camera try-on
   in 2026 is shoes and in-store screens. Our own measurement
   (`docs/camera-latency.md`) says a diffusion step on a free T4 is 15.6 s, so a
   live apparel camera needs hardware we do not have and a one-pass warping model
   we have not built.
