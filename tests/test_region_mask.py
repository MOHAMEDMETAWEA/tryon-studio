"""The region mask's rules, pinned with synthetic poses and no model.

These run on CPU in well under a second: the keypoints are made up, so nothing
here depends on a detector, a photo or a GPU. They exist because the failure
this module answers - a mask that is the person instead of the garment - is
invisible in the output until someone looks at a render.
"""

from __future__ import annotations

import numpy as np

from tryon_studio.engines.region_mask import Joint, identity_boxes, region_mask

W, H = 200, 400


def person_canvas() -> np.ndarray:
    """A crude standing figure: a light body on a dark backdrop."""
    image = np.full((H, W, 3), 30, dtype=np.uint8)
    image[40:370, 60:140] = 200  # body
    image[40:80, 85:115] = 200  # head
    return image


def standing(**overrides: object) -> dict[str, Joint]:
    points = {
        "nose": (100, 60),
        "left_eye": (92, 56),
        "right_eye": (108, 56),
        "left_ear": (86, 60),
        "right_ear": (114, 60),
        "left_shoulder": (70, 90),
        "right_shoulder": (130, 90),
        "left_elbow": (60, 150),
        "right_elbow": (140, 150),
        "left_wrist": (58, 210),
        "right_wrist": (142, 210),
        "left_hip": (75, 200),
        "right_hip": (125, 200),
        "left_knee": (78, 280),
        "right_knee": (122, 280),
        "left_ankle": (80, 350),
        "right_ankle": (120, 350),
    }
    joints = {name: Joint(float(x), float(y), 1.0) for name, (x, y) in points.items()}
    for name, value in overrides.items():
        joints[name] = value  # type: ignore[assignment]
    return joints


def rows_with(mask: np.ndarray) -> np.ndarray:
    return np.nonzero((mask > 127).any(axis=1))[0]


def test_one_piece_mask_runs_to_the_ankle() -> None:
    mask = region_mask((W, H), standing(), "one-pieces", person=person_canvas())
    rows = rows_with(mask)
    assert rows.size
    # The garment being replaced ends at the ankle, not at the new hem.
    assert rows.max() >= 345, rows.max()
    assert rows.max() <= H - 1


def test_tops_mask_stops_at_the_hip() -> None:
    mask = region_mask((W, H), standing(), "tops", person=person_canvas())
    rows = rows_with(mask)
    assert rows.max() < 240, rows.max()


def test_bottoms_mask_starts_at_the_hip_and_reaches_the_ankle() -> None:
    mask = region_mask((W, H), standing(), "bottoms", person=person_canvas())
    rows = rows_with(mask)
    assert rows.min() > 150, rows.min()
    assert rows.max() >= 345


def test_face_is_never_inside_the_mask() -> None:
    keypoints = standing()
    mask = region_mask((W, H), keypoints, "one-pieces", person=person_canvas(), dilate_px=0, feather_px=0)
    for name in ("face", "left_hand", "right_hand", "left_ankle", "right_ankle"):
        x0, y0, x1, y1 = identity_boxes(keypoints, (W, H))[name]
        assert (mask[y0:y1, x0:x1] > 127).sum() == 0, name


def test_low_confidence_keypoints_are_dropped_not_guessed() -> None:
    keypoints = standing(left_ankle=Joint(80, 350, 0.1), right_ankle=Joint(120, 350, 0.1))
    mask = region_mask((W, H), keypoints, "one-pieces", person=person_canvas())
    rows = rows_with(mask)
    # With no trustworthy ankle the mask still builds, from the knees.
    assert rows.size > 0
    assert rows.max() >= 300


def test_side_on_pose_uses_bands_not_keypoint_spread() -> None:
    # Hips almost coincident in x, shoulders wide: the spread is foreshortened.
    side = standing(left_hip=Joint(96, 200), right_hip=Joint(104, 200))
    mask = region_mask((W, H), side, "bottoms", person=person_canvas())
    assert (mask > 127).sum() > 1000


def test_mask_never_leaves_the_person() -> None:
    person = person_canvas()
    mask = region_mask((W, H), standing(), "one-pieces", person=person, dilate_px=0, feather_px=0)
    body = person.mean(axis=2) > 120
    assert (mask[~body] > 127).sum() == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
