"""
hand_utils.py
Shared helper functions for SignBridge AI.

These turn a MediaPipe result into a fixed 126-length numeric feature vector
(2 hands x 21 landmarks x 3 coords), and normalize it so the model learns
the SHAPE of the gesture, not where the hand happens to be in the frame or
how far it is from the camera. This normalization is what lets 3 different
people, sitting at different distances/positions, produce training data
that the model can generalize across.
"""

import numpy as np


def extract_landmarks(results):
    """
    Convert a mediapipe Hands 'results' object into a 126-length vector:
    [left_hand (63 values), right_hand (63 values)]
    Each hand = 21 landmarks x (x, y, z).

    If a hand isn't visible in this frame, its 63 values are left as zeros.
    This keeps the feature vector a fixed size even when only one hand
    (or no hand) is detected in a given frame.
    """
    left = np.zeros(21 * 3, dtype=np.float32)
    right = np.zeros(21 * 3, dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            # NOTE: this label is only correct if you fed MediaPipe a
            # mirror-flipped frame (cv2.flip(frame, 1)) before processing,
            # which your collection script does.
            label = handedness.classification[0].label  # "Left" or "Right"
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            ).flatten()

            if label == "Left":
                left = coords
            else:
                right = coords

    return np.concatenate([left, right])  # shape: (126,)


def _normalize_single_hand(coords_63):
    """
    Normalize one hand's 21x3 landmarks:
      1. Translate so the wrist (landmark 0) is the origin.
      2. Scale by the wrist -> middle-finger-MCP (landmark 9) distance,
         so a hand close to the camera and a hand far from the camera
         produce the same numbers.

    If the hand wasn't detected (all zeros), leave it as zeros.
    """
    if not np.any(coords_63):
        return coords_63

    pts = coords_63.reshape(21, 3).copy()
    wrist = pts[0].copy()
    pts -= wrist

    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        scale = 1.0
    pts /= scale

    return pts.flatten()


def normalize_frame(features_126):
    """Normalize both hands in a single 126-length frame vector."""
    left = _normalize_single_hand(features_126[:63])
    right = _normalize_single_hand(features_126[63:])
    return np.concatenate([left, right]).astype(np.float32)
