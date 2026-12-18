"""Tests for the licence-clean parser: band rules, labels, routing, fallback."""

from __future__ import annotations

import numpy as np

from tryon_studio.engines.own_parser import LABELS_TO_IDS
from tryon_studio.engines.seg_parser import (
    SegmentedPersonParser,
    band_from_keypoints,
    labelled_map,
)

H, W = 120, 80
KP = {
    "left_shoulder": (0.40, 0.25),
    "right_shoulder": (0.60, 0.25),
    "left_hip": (0.42, 0.50),
    "right_hip": (0.58, 0.50),
    "left_ankle": (0.42, 0.95),
    "right_ankle": (0.58, 0.95),
}


def _rows(band):
    rows = np.where(band.any(axis=1))[0]
    return int(rows.min()), int(rows.max())


def test_tops_band_stops_at_the_hips():
    top, bottom = _rows(band_from_keypoints(KP, "tops", (H, W)))
    assert top < int(0.25 * H)
    assert bottom <= int(0.55 * H)


def test_bottoms_band_starts_at_the_hips_and_reaches_the_ankles():
    top, bottom = _rows(band_from_keypoints(KP, "bottoms", (H, W)))
    assert top >= int(0.45 * H)
    assert bottom > int(0.90 * H)


def test_one_piece_band_covers_shoulders_to_ankles():
    top, bottom = _rows(band_from_keypoints(KP, "one-pieces", (H, W)))
    assert top < int(0.25 * H)
    assert bottom > int(0.90 * H)


def test_a_missing_landmark_returns_an_empty_band_rather_than_a_guess():
    band = band_from_keypoints({"left_shoulder": (0.4, 0.2)}, "tops", (H, W))
    assert not band.any()


def test_unknown_category_is_refused():
    try:
        band_from_keypoints(KP, "hats", (H, W))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_label_is_written_inside_the_band_only():
    person = np.ones((H, W), dtype=bool)
    band = band_from_keypoints(KP, "tops", (H, W))
    out = labelled_map(person, band, "tops")
    assert out[30, 40] == LABELS_TO_IDS["top"]
    assert out[110, 40] == 0


def test_label_is_written_inside_the_person_only():
    person = np.zeros((H, W), dtype=bool)
    person[30:50, 30:50] = True
    band = np.ones((H, W), dtype=bool)
    out = labelled_map(person, band, "bottoms")
    assert out[40, 40] == LABELS_TO_IDS["pants"]
    assert out[5, 5] == 0


class _StubSegmenter:
    def __init__(self, probability):
        self.probability = probability

    def person_probability(self, rgb):
        return np.full(rgb.shape[:2], self.probability, dtype=np.float32)


class _StubPose:
    def __init__(self, keypoints):
        self._keypoints = keypoints

    def keypoints(self, rgb):
        return self._keypoints


def _parser(probability, keypoints):
    parser = SegmentedPersonParser(segmenter=_StubSegmenter(probability), pose=_StubPose(keypoints))
    parser.category_hint = "tops"
    return parser


def test_a_person_with_pose_takes_the_person_route():
    parser = _parser(0.9, KP)
    out = parser.predict(np.full((H, W, 3), 128, dtype=np.uint8))
    assert parser.last_route == "person+pose"
    assert out[30, 40] == LABELS_TO_IDS["top"]
    assert out[110, 40] == 0


def test_a_person_without_pose_is_labelled_but_says_so():
    parser = _parser(0.9, {})
    out = parser.predict(np.full((H, W, 3), 128, dtype=np.uint8))
    assert parser.last_route == "person, no pose"
    assert out[30, 40] == LABELS_TO_IDS["top"]


def test_nothing_in_frame_returns_an_empty_map_instead_of_inventing_one():
    parser = _parser(0.0, {})
    flat = np.full((H, W, 3), 255, dtype=np.uint8)
    out = parser.predict(flat)
    assert parser.last_route == "nothing found"
    assert out.sum() == 0


def test_the_shim_can_carry_the_licence_clean_parser():
    import sys

    from tryon_studio.engines.own_parser import install_shim

    install_shim(SegmentedPersonParser)
    module = sys.modules["fashn_human_parser"]
    assert module.FashnHumanParser is SegmentedPersonParser
    assert module.__is_tryon_studio_shim__ is True
