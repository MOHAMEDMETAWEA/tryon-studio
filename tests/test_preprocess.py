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
