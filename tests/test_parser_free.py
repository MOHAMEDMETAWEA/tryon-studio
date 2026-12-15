"""The parser-free path reaches no parser, proved by counting calls.

The claim under test is not "the parser is not loaded" - the shim already
guarantees that - but "the parser is not called", which only a counter can show.
The fake pipeline raises from `predict`, so a regression fails loudly instead of
quietly parsing an image whose answer nothing reads.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tryon_studio.engines.parser_free import FashnHelpers, run_parser_free

PERSON = np.full((12, 8, 3), 200, dtype=np.uint8)
GARMENT = np.full((10, 6, 3), 40, dtype=np.uint8)


class CountingParser:
    """A parser that fails the test the moment anything calls it."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        raise AssertionError("the parser was called on the parser-free path")


class FakeTensor:
    """Enough of a tensor for the prelude: chainable and remembers its value."""

    def __init__(self, value=None) -> None:
        self.value = value
        self.dtype = None

    def unsqueeze(self, _dim):
        return self

    def repeat(self, *_shape):
        return self

    def to(self, *args, **kwargs):
        if "dtype" in kwargs:
            self.dtype = kwargs["dtype"]
        return self


class FakeTorch:
    def __init__(self) -> None:
        self.seeds: list[int] = []

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    class cuda:
        @staticmethod
        def manual_seed_all(_seed: int) -> None:
            return None

    @staticmethod
    def tensor(value):
        return FakeTensor(value)


class FakeDevice:
    type = "cpu"


class FakeResizePad:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []
        self.unpadded = 0

    def __call__(self, img, mem_padding=False, interpolation=None):
        self.calls.append(img)
        return img

    def unpad(self, img):
        self.unpadded += 1
        return img


class FakePipeline:
    """A duck-typed stand-in for fashn_vton's TryOnPipeline."""

    def __init__(self) -> None:
        self.device = FakeDevice()
        self.inference_dtype = "bfloat16"
        self.CATEGORY_TO_LABEL = {"tops": 1, "bottoms": 2, "one-pieces": 3}
        self.resize_pad_fn = FakeResizePad()
        self.hp_model = CountingParser()
        self.sampled = None
        self.pose_calls = 0
        self.logger = logging.getLogger("test_parser_free")

    def pre_resize(self, image, allow_upsampling=False):
        return image

    def pose_model(self, image):
        self.pose_calls += 1
        return np.zeros((17, 2), dtype=np.float32)

    def _sample(self, **kwargs):
        self.sampled = kwargs
        return ["rendered"]


class FakeCv2:
    INTER_NEAREST_EXACT = 0


def fake_helpers() -> FashnHelpers:
    return FashnHelpers(
        torch=FakeTorch(),
        np=np,
        cv2=FakeCv2(),
        draw_pose=lambda pose, height, width, grayscale=True: np.zeros(
            (height, width, 3), dtype=np.uint8
        ),
        get_dummy_dw_keypoints=lambda: np.zeros((17, 2), dtype=np.float32),
        numpy_to_torch=lambda img: FakeTensor(img),
        normalize_uint8_to_neg1_1=lambda tensor: tensor,
        PipelineOutput=lambda images: {"images": images},
    )


def test_the_parser_is_never_called():
    pipeline = FakePipeline()
    out = run_parser_free(
        pipeline,
        person_image=PERSON,
        garment_image=GARMENT,
        category="tops",
        helpers=fake_helpers(),
    )
    assert pipeline.hp_model.calls == 0
    assert out == {"images": ["rendered"]}


def test_the_model_is_handed_the_person_photo_untouched():
    pipeline = FakePipeline()
    run_parser_free(
        pipeline,
        person_image=PERSON,
        garment_image=GARMENT,
        category="tops",
        helpers=fake_helpers(),
    )
    clothing_agnostic = pipeline.resize_pad_fn.calls[0]
    assert np.array_equal(clothing_agnostic, PERSON)


def test_pose_is_detected_on_the_person_only():
    pipeline = FakePipeline()
    run_parser_free(
        pipeline,
        person_image=PERSON,
        garment_image=GARMENT,
        category="one-pieces",
        helpers=fake_helpers(),
    )
    assert pipeline.pose_calls == 1


def test_the_category_reaches_the_model():
    pipeline = FakePipeline()
    run_parser_free(
        pipeline,
        person_image=PERSON,
        garment_image=GARMENT,
        category="one-pieces",
        num_samples=2,
        helpers=fake_helpers(),
    )
    assert pipeline.sampled["garment_categories"].value == 3
    assert pipeline.resize_pad_fn.unpadded == 1


def test_an_on_model_garment_is_refused_rather_than_silently_parsed():
    pipeline = FakePipeline()
    with pytest.raises(ValueError, match="flat-lay"):
        run_parser_free(
            pipeline,
            person_image=PERSON,
            garment_image=GARMENT,
            category="tops",
            garment_photo_type="model",
            helpers=fake_helpers(),
        )
    assert pipeline.hp_model.calls == 0
