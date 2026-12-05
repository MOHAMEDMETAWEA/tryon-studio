"""The evaluation sheet has to measure what it claims to measure."""

import numpy as np
import pytest

from tryon_studio.evaluation import score_pair, ssim, straight_edge_share


def test_a_pasted_rectangle_scores_high_on_straight_edges():
    mask = np.zeros((200, 200), bool)
    mask[50:150, 40:160] = True
    assert straight_edge_share(mask) > 0.9


def test_a_round_region_does_not():
    yy, xx = np.mgrid[0:200, 0:200]
    mask = ((yy - 100) ** 2 + (xx - 100) ** 2) < 60**2
    assert straight_edge_share(mask) < 0.4


def test_ssim_is_one_for_the_same_image(person):
    assert ssim(person, person) == pytest.approx(1.0, abs=1e-6)


def test_ssim_drops_when_the_image_changes(person):
    from PIL import Image

    other = person.copy()
    other.paste(Image.new("RGB", (400, 400), (10, 10, 10)), (50, 300))
    assert ssim(person, other) < 0.98


def test_composite_output_fails_on_pasted_edges():
    """The committed composite output is a rectangle pasted on a torso."""
    pair = {
        "name": "t-shirt",
        "person": "examples/person_generated.png",
        "garment": "examples/garment_flatlay_generated.png",
        "category": "tops",
    }
    score = score_pair(pair, __import__("pathlib").Path("examples/composite_result_tops.png"))
    assert not score.ok
    assert "pasted edges" in [c.name for c in score.failures]
