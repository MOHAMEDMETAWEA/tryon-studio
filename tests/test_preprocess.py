from tryon_studio.preprocess import (
    detect_faces,
    garment_cutout,
    guess_category,
    mask_bbox,
    torso_quad,
)


def test_cutout_finds_the_shirt(garment):
    mask, box = garment_cutout(garment)
    assert 180 <= box.w <= 320
    assert 220 <= box.h <= 340
    # the white corners must be background
    assert mask[2, 2] == 0
    assert mask[box.y + box.h // 2, box.x + box.w // 2] > 0


def test_guess_category_uses_aspect_ratio(garment):
    mask, _ = garment_cutout(garment)
    assert guess_category(garment, mask) in {"tops", "one-pieces"}


def test_torso_quad_inside_image(person):
    quad = torso_quad(person, "tops")
    assert quad.shape == (4, 2)
    assert (quad[:, 0] >= 0).all() and (quad[:, 0] <= person.width - 1).all()
    assert (quad[:, 1] >= 0).all() and (quad[:, 1] <= person.height - 1).all()


def test_no_face_in_a_drawing(person):
    # the synthetic person has no photograph, so no face is claimed
    assert detect_faces(person) == []


def test_mask_bbox_of_empty_mask():
    import numpy as np

    box = mask_bbox(np.zeros((10, 20), dtype=np.uint8))
    assert (box.x, box.y, box.w, box.h) == (0, 0, 20, 10)


def test_crop_to_aspect_does_not_stretch(person):
    from tryon_studio.imageops import crop_to_aspect

    cropped = crop_to_aspect(person, (576, 864))
    assert abs(cropped.width / cropped.height - 576 / 864) < 0.01
    assert cropped.width <= person.width and cropped.height <= person.height


def test_torso_quad_keeps_a_tops_garments_own_aspect(person):
    # A flat-lay shirt is nearly square in its box while a fixed tops drop is
    # about 1.3 times as tall as it is wide. Warping the first into the second
    # squashes the garment horizontally: on the white shirt the sleeves collapsed
    # inside the body outline and the wearer's own top stayed visible at both
    # shoulders. The quad has to follow the garment it is carrying.
    fixed = torso_quad(person, "tops")
    square = torso_quad(person, "tops", aspect=0.96)
    fixed_w = fixed[:, 0].max() - fixed[:, 0].min()
    fixed_h = fixed[:, 1].max() - fixed[:, 1].min()
    square_w = square[:, 0].max() - square[:, 0].min()
    square_h = square[:, 1].max() - square[:, 1].min()
    assert square_w == fixed_w, "the shoulder line is anchored, not resized"
    assert square_h < fixed_h, "a squarer garment must fall less far"
    assert square_h / square_w < fixed_h / fixed_w


def test_torso_quad_aspect_applies_to_every_category(person):
    for category in ("tops", "bottoms", "one-pieces"):
        tall = torso_quad(person, category, aspect=1.6)
        squat = torso_quad(person, category, aspect=0.8)
        tall_h = tall[:, 1].max() - tall[:, 1].min()
        squat_h = squat[:, 1].max() - squat[:, 1].min()
        assert tall_h > squat_h, f"{category} ignored the garment's aspect"
