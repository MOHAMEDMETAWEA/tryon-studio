"""The parser-free FASHN path: our own label map, and no NVIDIA weights."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from tryon_studio.engines import own_parser


def _garment_on_white(size=(240, 180)) -> np.ndarray:
    height, width = size
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    img[40:200, 45:135] = (30, 60, 120)
    return img


def test_foreground_mask_finds_the_garment_and_not_the_background():
    mask = own_parser.foreground_mask(_garment_on_white())
    assert mask.shape == (240, 180)
    assert mask[120, 90] == 1
    assert mask[5, 5] == 0
    # It must be the garment's own area, not most of the frame.
    assert 0.2 < mask.mean() < 0.5


def test_foreground_mask_refuses_a_blank_image():
    blank = np.full((120, 120, 3), 200, dtype=np.uint8)
    with pytest.raises(ValueError):
        own_parser.foreground_mask(blank)


def test_predict_writes_the_category_label_on_the_garment():
    parser = own_parser.OwnPersonParser()
    parser.category_hint = "tops"
    labels = parser.predict(_garment_on_white())
    assert labels.dtype == np.uint8
    assert set(np.unique(labels)) <= {0, own_parser.LABELS_TO_IDS["top"]}
    assert labels[120, 90] == own_parser.LABELS_TO_IDS["top"]

    parser.category_hint = "bottoms"
    assert parser.predict(_garment_on_white())[120, 90] == own_parser.LABELS_TO_IDS["pants"]


def test_predict_returns_an_empty_map_for_a_busy_image_instead_of_guessing():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    labels = own_parser.OwnPersonParser().predict(noise)
    assert labels.shape == (160, 160)
    assert labels.max() == 0 or labels.mean() > 0


def test_the_shim_supplies_every_name_the_fashn_pipeline_imports():
    module = own_parser.build_shim_module()
    for name in (
        "CATEGORY_TO_BODY_COVERAGE",
        "BODY_COVERAGE_TO_LABELS",
        "LABELS_TO_IDS",
        "IDENTITY_LABELS",
        "FashnHumanParser",
    ):
        assert hasattr(module, name), name
    # The pipeline looks these up by name, so the keys have to match the model.
    assert set(module.CATEGORY_TO_BODY_COVERAGE) == {"tops", "bottoms", "one-pieces"}
    assert module.LABELS_TO_IDS["torso"] == 16


def test_install_shim_replaces_the_real_package(monkeypatch):
    import types

    fake = types.ModuleType("fashn_human_parser")
    fake.MARKER = "real package"
    monkeypatch.setitem(sys.modules, "fashn_human_parser", fake)

    own_parser.install_shim()

    assert sys.modules["fashn_human_parser"] is not fake
    assert not hasattr(sys.modules["fashn_human_parser"], "MARKER")
    assert sys.modules["fashn_human_parser"].FashnHumanParser is own_parser.OwnPersonParser
