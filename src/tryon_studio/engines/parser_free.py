"""Run the FASHN pipeline without ever calling its human parser.

Why this file exists: ``fashn_vton.pipeline.TryOnPipeline.__call__`` parses the
person image and the garment image on every render, *before* it looks at
``segmentation_free``, so that flag cannot keep the parser out of the call. On the
path this module serves, both parser answers are unused: maskless inference keeps
the person photo untouched, and a flat-lay garment is never masked. Skipping the
two calls removes a SegFormer forward pass per image and stops a stand-in parser
that returns an empty map by design on a busy background from being blamed for
anything downstream.

``run_parser_free`` is upstream's ``__call__`` with those two calls removed and
nothing else changed. It is copied from ``fashn_vton/pipeline.py`` in
fashn-AI/fashn-vton-1.5, whose code is Apache-2.0, and the Apache 2.0 licence
covers the copy. Keep it a faithful copy: if the upstream body changes, this has
to change with it.

The model helpers are injected so the control flow can be tested without torch,
CUDA or the weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FashnHelpers:
    """Everything ``run_parser_free`` needs from the FASHN package."""

    torch: Any
    np: Any
    cv2: Any
    draw_pose: Any
    get_dummy_dw_keypoints: Any
    numpy_to_torch: Any
    normalize_uint8_to_neg1_1: Any
    PipelineOutput: Any


def load_helpers() -> FashnHelpers:
    """Import the FASHN helpers. Only call this where the package is installed."""
    import cv2
    import numpy as np
    import torch
    from fashn_vton.dwpose import draw_pose
    from fashn_vton.pipeline import PipelineOutput
    from fashn_vton.utils import (
        get_dummy_dw_keypoints,
        normalize_uint8_to_neg1_1,
        numpy_to_torch,
    )

    return FashnHelpers(
        torch=torch,
        np=np,
        cv2=cv2,
        draw_pose=draw_pose,
        get_dummy_dw_keypoints=get_dummy_dw_keypoints,
        numpy_to_torch=numpy_to_torch,
        normalize_uint8_to_neg1_1=normalize_uint8_to_neg1_1,
        PipelineOutput=PipelineOutput,
    )


def run_parser_free(
    pipeline: Any,
    *,
    person_image: Any,
    garment_image: Any,
    category: str,
    garment_photo_type: str = "flat-lay",
    num_samples: int = 1,
    num_timesteps: int = 30,
    guidance_scale: float = 1.5,
    skip_cfg_last_n_steps: int = 1,
    seed: int = 42,
    helpers: FashnHelpers | None = None,
) -> Any:
    """Dress ``person_image`` in ``garment_image`` without parsing either one.

    Flat-lay garment photos only. An on-model garment photo needs the garment mask,
    which needs the parser, so that case must not come through here.
    """
    if garment_photo_type != "flat-lay":
        raise ValueError(
            "the parser-free path serves flat-lay garments only; an on-model garment "
            "photo needs a garment mask, which is what the parser is for"
        )

    h = helpers or load_helpers()
    torch, np = h.torch, h.np

    torch.manual_seed(seed)
    if pipeline.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # Pre-resize for pose detection quality (upstream, unchanged).
    person_image = pipeline.pre_resize(person_image, allow_upsampling=False)
    garment_image = pipeline.pre_resize(garment_image, allow_upsampling=False)

    person_image_np = np.array(person_image)
    garment_image_np = np.array(garment_image)

    # Pose detection (DWPose expects BGR). A flat-lay has no pose of its own.
    person_pose = pipeline.pose_model(person_image_np[..., ::-1])
    garment_pose = h.get_dummy_dw_keypoints()

    person_pose_img = h.draw_pose(
        person_pose, person_image_np.shape[0], person_image_np.shape[1], grayscale=True
    )
    garment_pose_img = h.draw_pose(
        garment_pose,
        garment_image_np.shape[0],
        garment_image_np.shape[1],
        grayscale=True,
    )

    # Upstream parses both images here. On this path neither answer is read:
    # maskless hands the model the person photo exactly as it arrived, and a
    # flat-lay garment image is returned unchanged by the garment step.
    ca_image = person_image_np.copy()
    garment_image_processed = garment_image_np

    ca_image = pipeline.resize_pad_fn(ca_image, mem_padding=True)
    garment_image_processed = pipeline.resize_pad_fn(garment_image_processed)
    person_pose_img = pipeline.resize_pad_fn(
        person_pose_img, interpolation=h.cv2.INTER_NEAREST_EXACT
    )
    garment_pose_img = pipeline.resize_pad_fn(
        garment_pose_img, interpolation=h.cv2.INTER_NEAREST_EXACT
    )

    def prepare_tensor(img: Any) -> Any:
        t = h.numpy_to_torch(img).unsqueeze(0)
        t = h.normalize_uint8_to_neg1_1(t)
        t = t.to(pipeline.device).repeat(num_samples, 1, 1, 1)
        return t

    ca_tensor = prepare_tensor(ca_image)
    garment_tensor = prepare_tensor(garment_image_processed)
    person_pose_tensor = prepare_tensor(person_pose_img)
    garment_pose_tensor = prepare_tensor(garment_pose_img)

    garment_categories = (
        torch.tensor(pipeline.CATEGORY_TO_LABEL[category])
        .unsqueeze(0)
        .repeat(num_samples)
        .to(pipeline.device)
    )

    ca_tensor = ca_tensor.to(dtype=pipeline.inference_dtype)
    garment_tensor = garment_tensor.to(dtype=pipeline.inference_dtype)
    person_pose_tensor = person_pose_tensor.to(dtype=pipeline.inference_dtype)
    garment_pose_tensor = garment_pose_tensor.to(dtype=pipeline.inference_dtype)

    pipeline.logger.info(f"Running inference with {num_timesteps} timesteps...")
    images = pipeline._sample(
        ca_images=ca_tensor,
        garment_images=garment_tensor,
        person_poses=person_pose_tensor,
        garment_poses=garment_pose_tensor,
        garment_categories=garment_categories,
        num_timesteps=num_timesteps,
        guidance_scale=guidance_scale,
        skip_cfg_last_n_steps=skip_cfg_last_n_steps,
    )

    images = [pipeline.resize_pad_fn.unpad(img) for img in images]

    pipeline.logger.info(f"Generated {len(images)} images")

    return h.PipelineOutput(images=images)
