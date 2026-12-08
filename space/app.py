"""Gradio app for a ZeroGPU Space: the real try-on engine, one image at a time.

Not published yet. Everything below is the code that would run there; the one
number it does not have is a render time on this Space, so it does not claim one.

Two things are deliberate:

* The engine and the weights are loaded once and kept. Loading takes minutes, and
  paying it on every request would make the Space useless.
* ``@spaces.GPU(duration=600)`` declares the GPU seconds one render may take.
  ZeroGPU charges the declared duration, not the measured one, so 600 s is the
  honest ceiling for 30 steps: 30 steps at about 15.6 s/step measured on a T4 is
  421-468 s (docs/benchmarks.md), and the first call also builds the pipeline.
  Lower the slider and the declaration together if the quota matters more than
  the last few steps.
"""

from __future__ import annotations

import os
import time

# Before tryon_studio.engines.fashn is imported: it reads this at import time.
WEIGHTS = os.environ.setdefault("TRYON_FASHN_WEIGHTS", "/data/weights")

import gradio as gr  # noqa: E402
import spaces  # noqa: E402

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest  # noqa: E402
from tryon_studio.engines.base import EngineFailed, EngineUnavailable, get_engine  # noqa: E402

MODEL_REPO = "fashn-ai/fashn-vton-1.5"
POSE_REPO = "fashn-ai/DWPose"
POSE_FILES = ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")

_engine = None


def weights_present() -> bool:
    return os.path.isfile(os.path.join(WEIGHTS, "model.safetensors")) and all(
        os.path.isfile(os.path.join(WEIGHTS, "dwpose", name)) for name in POSE_FILES
    )


def ensure_weights() -> None:
    """Fetch the Apache-2.0 weights into the Space's persistent /data, once.

    Same two downloads as scripts/download_weights.py. The human parser is not
    fetched: this repository replaces it (src/tryon_studio/engines/own_parser.py)
    and its weights inherit NVIDIA's SegFormer licence.
    """
    if weights_present():
        return
    from huggingface_hub import hf_hub_download

    os.makedirs(os.path.join(WEIGHTS, "dwpose"), exist_ok=True)
    hf_hub_download(repo_id=MODEL_REPO, filename="model.safetensors", local_dir=WEIGHTS)
    for name in POSE_FILES:
        hf_hub_download(
            repo_id=POSE_REPO, filename=name, local_dir=os.path.join(WEIGHTS, "dwpose")
        )


def engine():
    global _engine
    if _engine is None:
        ensure_weights()
        _engine = get_engine("fashn")
    return _engine


@spaces.GPU(duration=600)
def try_on(person, garment, category: str, photo_type: str, steps: int, guidance: float):
    if person is None or garment is None:
        return None, "محتاج صورة شخص وصورة قطعة."
    request = TryOnRequest(
        person=person,
        garment=garment,
        category=Category.parse(category),
        garment_photo_type=GarmentPhotoType.parse(photo_type),
        steps=int(steps),
        guidance_scale=float(guidance),
        consent=True,
        engine="fashn",
    )
    started = time.perf_counter()
    try:
        result = engine().run(request)
    except EngineUnavailable as exc:
        return None, f"المحرّك مش متاح على الـSpace ده: {exc}"
    except EngineFailed as exc:
        return None, f"المحرّك رفض الصور: {exc}"
    except Exception as exc:  # noqa: BLE001 - show the real error, do not fake an image
        return None, f"فشل: {type(exc).__name__}: {exc}"
    if not result.images:
        return None, "المحرّك رجّع من غير صورة."
    seconds = time.perf_counter() - started
    return (
        result.images[0],
        f"{seconds:.1f} ثانية على الـGPU · {int(steps)} خطوة · guidance {guidance} · "
        f"مقاس {result.images[0].size[0]}×{result.images[0].size[1]}",
    )


with gr.Blocks(title="tryon-studio") as demo:
    gr.Markdown(
        "### try-on بمحرّك حقيقي (FASHN VTON v1.5، أوزان Apache-2.0)\n"
        "صورة شخص + صورة قطعة = صورة الشخص لابس القطعة.\n\n"
        "**مش كاميرا حية.** الخطوة الواحدة حوالي 15 ثانية على GPU، والكاميرا محتاجة "
        "200 مللي في الإطار، فالكاميرا عندنا معاينة بس والجودة هنا.\n\n"
        "**حدود حقيقية:** شخص واحد في الصورة · مفيش كاب ولا جزمة ولا أطفال · "
        "القطعة top أو bottom أو dress · أول طلب بياخد دقايق لأنه بيحمّل الأوزان."
    )
    with gr.Row():
        person_in = gr.Image(label="صورة الشخص", type="pil")
        garment_in = gr.Image(label="صورة القطعة", type="pil")
    with gr.Row():
        category_in = gr.Dropdown(["tops", "bottoms", "one-pieces"], value="tops", label="الفئة")
        photo_in = gr.Dropdown(["flat-lay", "model"], value="flat-lay", label="نوع صورة القطعة")
    with gr.Row():
        steps_in = gr.Slider(8, 30, value=30, step=1, label="خطوات (أقل = أسرع)")
        guidance_in = gr.Slider(1.0, 3.0, value=1.5, step=0.1, label="guidance")
    run = gr.Button("ولّد", variant="primary")
    image_out = gr.Image(label="النتيجة")
    note_out = gr.Textbox(label="التقرير", lines=2)
    run.click(
        try_on,
        [person_in, garment_in, category_in, photo_in, steps_in, guidance_in],
        [image_out, note_out],
    )

if __name__ == "__main__":
    demo.launch()
