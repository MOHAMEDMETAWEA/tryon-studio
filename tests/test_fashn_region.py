"""The seam where the region mask reaches the FASHN pipeline.

The claim under test is narrow and it is the one that matters: when a caller
supplies a region mask, the pipeline is asked for masked inference and is handed
that region as its parse map; when it does not, the call is exactly what it was
before. No weights, no GPU and no fashn_vton install are needed - the pipeline is
faked the same way tests/test_engines.py fakes it.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from PIL import Image

from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
from tryon_studio.engines.fashn import CATEGORY_LABEL, FashnEngine

W, H = 32, 48


@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    """A pipeline that records the kwargs and what its parser was asked."""
    seen: dict[str, object] = {}

    class FakeParser:
        category_hint = None

        def predict(self, _image):
            seen["parser_called"] = True
            return np.zeros((H, W), dtype=np.uint8)

    class FakePipeline:
        def __init__(self, weights_dir=None, device=None):
            self.hp_model = FakeParser()

        def __call__(self, **kwargs):
            seen["kwargs"] = kwargs
            seen["parse"] = self.hp_model.predict(None)
            return types.SimpleNamespace(images=[Image.new("RGB", (W, H))])

    fake = types.ModuleType("fashn_vton")
    fake.TryOnPipeline = FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fashn_vton", fake)
    monkeypatch.delitem(sys.modules, "fashn_human_parser", raising=False)
    return seen


def request_for(category: Category) -> TryOnRequest:
    return TryOnRequest(
        person=Image.new("RGB", (W, H)),
        garment=Image.new("RGB", (W, H)),
        category=category,
        garment_photo_type=GarmentPhotoType.FLAT_LAY,
        steps=8,
    )


def test_without_a_region_mask_the_call_is_unchanged(fake_pipeline, tmp_path):
    engine = FashnEngine(weights_dir=str(tmp_path))
    result = engine.run(request_for(Category.ONE_PIECES))
    assert fake_pipeline["kwargs"]["segmentation_free"] is True
    assert result.meta["parser"] == "stand-in"


def test_a_region_mask_turns_masking_on_and_is_what_the_pipeline_reads(fake_pipeline, tmp_path):
    engine = FashnEngine(weights_dir=str(tmp_path))
    mask = np.zeros((H, W), dtype=bool)
    mask[10:30, 8:24] = True
    engine.region_mask = mask
    result = engine.run(request_for(Category.ONE_PIECES))

    assert fake_pipeline["kwargs"]["segmentation_free"] is False
    assert result.meta["parser"] == "region"
    parse = fake_pipeline["parse"]
    assert parse.shape == (H, W)
    # Every pixel in the region carries the category's label and nothing else
    # does, so the pipeline masks the region and not the person.
    assert set(np.unique(parse)) == {0, CATEGORY_LABEL["one-pieces"]}
    assert int((parse > 0).sum()) == int(mask.sum())


def test_the_label_follows_the_category(fake_pipeline, tmp_path):
    engine = FashnEngine(weights_dir=str(tmp_path))
    engine.region_mask = np.ones((H, W), dtype=bool)
    engine.run(request_for(Category.BOTTOMS))
    parse = fake_pipeline["parse"]
    assert set(np.unique(parse)) == {CATEGORY_LABEL["bottoms"]}
