"""
preprocess_dataset.py

Reads raw_videos/<GESTURE>/<PERSON>/*.mp4, extracts MediaPipe landmarks,
normalizes them, and saves .npy files to dataset/<GESTURE>/ using a
sliding window to augment the data.

Example structure:
    raw_videos/
        HELLO/
            person1/
                hello_1.mp4
                hello_2.mp4
            person2/
                hello_1.mp4
        THANK_YOU/
            person1/
                ty_1.mp4

Output:
    dataset/
        HELLO/
            HELLO_1.npy
            HELLO_2.npy
            ...
        THANK_YOU/
            THANK_YOU_1.npy
            ...

Each .npy has shape (WINDOW_SIZE, 126).

Usage:
    python preprocess_dataset.py
"""

import os
import sys
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hand_utils import extract_landmarks, normalize_frame

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "legacy" / "raw_videos"
OUTPUT_DIR = ROOT / "data" / "legacy" / "dataset"
WINDOW_SIZE = 40
STEP_SIZE = 20


def process_video(video_path):
    """Extract normalized landmarks from every frame of a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  Cannot open {video_path}")
        return []

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.7,
    )

    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        features = normalize_frame(extract_landmarks(result))
        frames.append(features)

    cap.release()
    hands.close()
    return np.array(frames, dtype=np.float32) if frames else np.empty((0, 126))


def sliding_window_clips(seq):
    """Split a (T, 126) sequence into overlapping clips using a sliding window."""
    if len(seq) < WINDOW_SIZE:
        return [seq]
    clips = []
    for start in range(0, len(seq) - WINDOW_SIZE + 1, STEP_SIZE):
        clips.append(seq[start : start + WINDOW_SIZE])
    return clips


def main():
    print("Preprocessing dataset from raw_videos/ ...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gesture_dirs = sorted(
        d for d in RAW_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")
    )

    if not gesture_dirs:
        print(f"No gesture directories found in {RAW_DIR}/")
        print("Place videos like: raw_videos/<GESTURE>/<PERSON>/*.mp4")
        return

    for gesture_dir in gesture_dirs:
        gesture = gesture_dir.name
        out_dir = OUTPUT_DIR / gesture
        out_dir.mkdir(parents=True, exist_ok=True)

        video_paths = sorted(gesture_dir.rglob("*.mp4"))
        if not video_paths:
            print(f"  No MP4 files in {gesture_dir}")
            continue

        print(f"  Processing {gesture} ({len(video_paths)} videos)")

        sample_idx = 1
        for vp in video_paths:
            print(f"    {vp.relative_to(RAW_DIR.parent)}")
            seq = process_video(vp)
            if len(seq) == 0:
                print(f"      No landmarks extracted, skipping")
                continue

            clips = sliding_window_clips(seq)
            for clip in clips:
                fname = f"{gesture}_{sample_idx}.npy"
                np.save(str(out_dir / fname), clip)
                sample_idx += 1

            print(f"      {len(clips)} clips ({seq.shape[0]} frames)")

        total_samples = sample_idx - 1
        print(f"  → {total_samples} samples saved to dataset/{gesture}/\n")

    print("Done.")


if __name__ == "__main__":
    main()
