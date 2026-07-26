"""Collect labelled webcam landmarks for static ASL alphabet signs.

Usage: python collect_alphabet_data.py [A]
Press any letter key to select its label. Hold the sign steady and press SPACE
to collect 250 samples.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from alphabet_utils import create_detector, draw_landmarks, landmarks_to_features

SAMPLES_PER_LETTER = 250
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "alphabet"


def main():
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and
                             (len(sys.argv[1]) != 1 or not sys.argv[1].isalpha())):
        print("Usage: python collect_alphabet_data.py [LETTER]  (example: A)")
        return
    label = sys.argv[1].upper() if len(sys.argv) == 2 else "A"

    mp, detector = create_detector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    collecting = False
    saved = 0
    timestamp_ms = 0
    print("Press A-Z to select a letter, then SPACE to collect its samples.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms += 33
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
            )
            draw_landmarks(frame, result)

            if collecting and result.hand_landmarks:
                output = DATA_DIR / label
                output.mkdir(parents=True, exist_ok=True)
                np.save(output / f"{time.time_ns()}.npy", landmarks_to_features(result))
                saved += 1
                if saved >= SAMPLES_PER_LETTER:
                    collecting = False
                    print(f"Saved {saved} samples for {label}.")

            status = "COLLECTING" if collecting else "SPACE: start collecting"
            cv2.putText(frame, f"Letter: {label}  {saved}/{SAMPLES_PER_LETTER}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 0, 255) if collecting else (255, 255, 255), 2)
            cv2.putText(frame, "A-Z: choose letter | SPACE: collect", (15, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.imshow("Collect ASL Alphabet Data", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not collecting:
                collecting, saved = True, 0
            elif ord("a") <= key <= ord("z"):
                label = chr(key).upper()
                collecting, saved = False, 0
                print(f"Selected {label}. Show that sign and press SPACE.")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
