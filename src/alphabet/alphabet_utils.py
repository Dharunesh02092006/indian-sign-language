"""Shared MediaPipe Tasks helpers for the ASL alphabet demo."""

from pathlib import Path

import numpy as np


FEATURE_COUNT = 126  # 21 landmarks × (x, y, z) × left/right hand
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"


def create_detector():
    """Return a video-mode Hand Landmarker using the model bundled in models/."""
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Hand model not found: {MODEL_PATH}. Run dedact.py once to download it."
        )

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    return mp, vision.HandLandmarker.create_from_options(options)


def landmarks_to_features(result):
    """Convert a Tasks HandLandmarkerResult to normalized 126-value features."""
    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)

    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        points = np.array([(point.x, point.y, point.z) for point in landmarks], dtype=np.float32)
        target = left if handedness[0].category_name == "Left" else right
        target[:] = points

    return np.concatenate([_normalize(left).ravel(), _normalize(right).ravel()])


def _normalize(points):
    """Make features independent of the hand's position and apparent size."""
    if not np.any(points):
        return points
    normalized = points.copy()
    normalized -= normalized[0]  # wrist at origin
    scale = np.linalg.norm(normalized[9])  # wrist to middle MCP
    normalized /= max(scale, 1e-6)
    return normalized


def draw_landmarks(frame, result):
    """Draw a compact skeleton without depending on the removed solutions API."""
    connections = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7),
                   (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
                   (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                   (18, 19), (19, 20), (0, 17))
    height, width = frame.shape[:2]
    for hand in result.hand_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        for start, end in connections:
            import cv2
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
        for point in points:
            import cv2
            cv2.circle(frame, point, 3, (0, 200, 255), -1)
