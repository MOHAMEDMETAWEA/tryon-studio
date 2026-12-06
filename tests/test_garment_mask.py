"""The colour metric has to measure the garment, not the whole changed region.

The trousers pair scored 117 delta E while the render plainly showed charcoal
trousers: the changed region covered the unchanged tee and background, and the
median of that mixture is a colour neither garment has.
"""

from __future__ import annotations

import numpy as np

from tryon_studio import metrics as m

GREY_TOP = (198, 198, 200)
BLUE_JEANS = (70, 110, 175)  # a clear blue: far enough from charcoal to register as changed
CHARCOAL = (75, 75, 76)


def _scene(bottom: tuple[int, int, int], top: tuple[int, int, int] = GREY_TOP) -> np.ndarray:
    img = np.zeros((400, 240, 3), dtype=np.uint8)
    img[:200] = top
    img[200:] = bottom
    return img


def _garment(colour: tuple[int, int, int]) -> np.ndarray:
    img = np.full((400, 240, 3), 255, dtype=np.uint8)
    img[40:360, 40:200] = colour
    return img


def test_colour_mask_measures_the_trousers_not_the_tee() -> None:
    person = _scene(BLUE_JEANS)
    # the model re-renders the tee as well, slightly darker: that is what puts a
    # second garment into the changed region and poisoned the median
    output = _scene(CHARCOAL, top=(150, 150, 156))
    garment = _garment(CHARCOAL)

    base = m.changed_mask(person, output)
    refined = m.garment_colour_mask(person, output, garment, base)

    old = m.color_metrics(garment, output, base)
    new = m.color_metrics(garment, output, refined)

    assert old["color_ok"] and new["color_ok"]
    assert old["delta_e00"] > 10, "the mixture of tee and trousers should read far off"
    assert new["delta_e00"] < 2, "the trousers alone are the garment's own colour"
    # the refined mask has to be smaller than the changed region: that is the fix
    assert refined.sum() < base.sum()


def test_nothing_moved_toward_the_garment_reports_no_refined_number() -> None:
    person = _scene(BLUE_JEANS)
    output = _scene((200, 40, 40))  # red, not charcoal
    garment = _garment(CHARCOAL)

    base = m.changed_mask(person, output)
    refined = m.garment_colour_mask(person, output, garment, base)
    assert refined.sum() < base.sum() * 0.5

    result = m.evaluate_pair(person, garment, output)
    # the refined number is absent rather than invented over the wrong pixels
    assert "delta_e00_garment" not in result.metrics
    assert result.metrics["garment_colour_frac"] < 0.05


def test_evaluate_pair_reports_the_refined_number_next_to_the_gate() -> None:
    person = _scene(BLUE_JEANS)
    output = _scene(CHARCOAL, top=(150, 150, 156))
    garment = _garment(CHARCOAL)

    result = m.evaluate_pair(person, garment, output)
    metrics = result.metrics
    # the gate keeps the changed-region number, which the mixture inflates
    assert metrics["delta_e00"] > 10
    # the refined number is the one that describes the trousers
    assert metrics["delta_e00_garment"] < 3
    assert metrics["garment_colour_frac"] > 0.0


def test_white_garment_on_white_background_still_gets_a_colour() -> None:
    # a white shirt on a white sweep is under the 12 Lab foreground threshold, so
    # flatlay_mask comes back nearly empty: the flat-lay is almost all garment, so
    # the centre of the frame is the garment
    white = (248, 248, 247)
    person = _scene(BLUE_JEANS)
    output = _scene((245, 245, 244))
    garment = _garment(white)

    lab = m.garment_lab(garment)
    assert lab is not None
    assert lab[0] > 90  # L* of a near-white shirt
    result = m.evaluate_pair(person, garment, output)
    assert result.metrics["color_ok"] is True
    assert result.metrics["garment_color_class"] in {"white", "light"}
