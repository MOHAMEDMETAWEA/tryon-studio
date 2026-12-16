"""Keypoints for a photo, from a real detector rather than by eye.

The pipeline uses DWPose, whose ONNX models need the fashn_vton pose package
and a torch install. This script exists to get real detector output on CPU
without either, so the region mask can be measured against detected joints
instead of hand-placed ones. MediaPipe Pose is Apache-2.0, and the region mask
does not care which detector produced the joints - only that they are joints.

Usage:
    python3 pose_keypoints.py PHOTO.jpg [--model PATH] [--out PATH]

Writes JSON in the shape region_mask.Joint expects:
    {"nose": {"x": .., "y": .., "confidence": ..}, ...}
"""

from __future__ import annotations

import argparse
import json

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

# MediaPipe's 33-landmark indices for the 17 COCO joints the mask needs.
COCO_FROM_MEDIAPIPE = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


def detect(photo: str, model: str) -> dict[str, dict[str, float]]:
    width, height = Image.open(photo).size
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image.create_from_file(photo))
    if not result.pose_landmarks:
        raise SystemExit(f"no pose found in {photo}")
    landmarks = result.pose_landmarks[0]
    out: dict[str, dict[str, float]] = {}
    for name, index in COCO_FROM_MEDIAPIPE.items():
        landmark = landmarks[index]
        out[name] = {
            "x": round(float(landmark.x) * width, 1),
            "y": round(float(landmark.y) * height, 1),
            "confidence": round(float(getattr(landmark, "visibility", 1.0) or 1.0), 3),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("photo")
    parser.add_argument("--model", default="/tmp/pose_landmarker_lite.task")
    parser.add_argument("--out", default="/tmp/keypoints.json")
    args = parser.parse_args()
    points = detect(args.photo, args.model)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(points, handle, indent=2, sort_keys=True)
    print(json.dumps(points, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
