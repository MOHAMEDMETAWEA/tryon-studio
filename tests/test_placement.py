"""Placement, warping and the compositing helpers that keep a garment from
looking stuck on. These are geometry and colour tests on synthetic images: they
can fail, and each one names the failure it is looking for."""

from __future__ import annotations

import numpy as np
from PIL import Image

from tryon_studio.postprocess import bleed_edges, shade_like_person, skin_reference
from tryon_studio.preprocess import (
    garment_crotch_fraction,
    garment_placement,
    warp_garment,
)


def _person(width: int = 400, height: int = 1200) -> Image.Image:
    """A grey frame with a dark head blob, so a face is not required."""
    img = Image.new("RGB", (width, height), (200, 200, 200))
    px = np.array(img)
    px[80:220, 150:250] = (60, 60, 60)
    px[220:900, 120:280] = (90, 90, 90)
    return Image.fromarray(px)


def test_anchors_run_down_the_body_in_order() -> None:
    placement = garment_placement(_person(), "tops")
    a = placement.anchors
    assert a.shoulder < a.waist < a.crotch < a.knee < a.ankle
    assert a.ankle <= a.height


def test_trousers_are_two_bands_ending_at_the_ankle() -> None:
    placement = garment_placement(_person(), "bottoms", crotch_fraction=0.34)
    assert len(placement.bands) == 2
    assert placement.bands[1].src_top == 0.34
    # The cuffs reach the ankle instead of stopping at the calf, which is where
    # the old fixed trapezoid put them on the real example pair.
    assert abs(placement.bottom - placement.anchors.ankle) < 2
    assert abs(placement.top - placement.anchors.waist) < 2
    assert placement.bottom - placement.top > 400


def test_one_piece_runs_shoulder_to_knee() -> None:
    placement = garment_placement(_person(), "one-pieces")
    assert len(placement.bands) == 1
    assert abs(placement.top - placement.anchors.shoulder) < 2
    assert abs(placement.bottom - placement.anchors.knee) < 2


def test_crotch_fraction_is_found_on_a_split_cut_out() -> None:
    alpha = np.zeros((100, 60), np.uint8)
    alpha[0:30] = 255  # waistband: one solid block
    alpha[30:, 0:25] = 255  # left leg
    alpha[30:, 35:60] = 255  # right leg
    fraction = garment_crotch_fraction(alpha)
    assert 0.28 <= fraction <= 0.34


def test_crotch_fraction_falls_back_when_the_cut_out_never_splits() -> None:
    alpha = np.zeros((100, 60), np.uint8)
    alpha[:, 5:55] = 255
    assert garment_crotch_fraction(alpha) == 0.34


def test_warp_is_transparent_outside_the_placement_and_opaque_inside() -> None:
    person = _person()
    placement = garment_placement(person, "tops")
    crop = np.zeros((200, 100, 4), np.uint8)
    crop[:, :, 0] = 200
    crop[:, :, 3] = 255
    warped = warp_garment(crop, placement, person.size)
    alpha = warped[:, :, 3]
    assert alpha[int(placement.top) - 5].max() == 0
    middle = int((placement.top + placement.bottom) / 2)
    assert alpha[middle].max() > 200


def test_bleed_edges_replaces_a_pale_rim_with_interior_colour() -> None:
    crop = np.zeros((40, 40, 4), np.float32)
    crop[8:32, 8:32, :3] = (200, 30, 30)
    crop[8:32, 8:32, 3] = 255
    crop[8:32, 6:8, :3] = (250, 250, 250)  # background colour left on the rim
    crop[8:32, 6:8, 3] = 90
    bled = bleed_edges(crop, rounds=2)
    rim = bled[20, 6, :3]
    assert rim[0] < 240, f"rim kept its background colour: {rim}"


def test_shading_transfer_stays_inside_its_limits() -> None:
    person = np.zeros((100, 100, 3), np.float32)
    person[:, :50] = 40
    person[:, 50:] = 220
    garment = np.full((100, 100, 3), 120, np.float32)
    alpha = np.ones((100, 100), np.float32)
    shaded = shade_like_person(garment, person, alpha, sigma=8.0)
    assert shaded.min() >= 120 * 0.88 - 1
    assert shaded.max() <= 120 * 1.12 + 1
    assert shaded[:, :50].mean() < shaded[:, 50:].mean()


def test_skin_reference_refuses_a_frame_with_no_skin() -> None:
    person = np.full((200, 200, 3), 30, np.uint8)
    from tryon_studio.preprocess import Box

    assert skin_reference(person, Box(80, 40, 40, 50)) is None
