"""The engine's mask setting follows the category, so a caller cannot forget it."""

from tryon_studio.queue_render import segmentation_free_for


def test_one_pieces_is_masked_by_default():
    assert segmentation_free_for("one-pieces") is False


def test_tops_stays_maskless():
    assert segmentation_free_for("tops") is True


def test_bottoms_stays_maskless_until_its_masked_cell_runs():
    assert segmentation_free_for("bottoms") is True


def test_the_category_is_normalised_before_the_lookup():
    assert segmentation_free_for(" One-Pieces ") is False
