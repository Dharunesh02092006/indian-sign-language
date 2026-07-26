"""Live static ASL alphabet prediction. Usage: python predict_alphabet.py"""

import pickle
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from alphabet_utils import create_detector, draw_landmarks, landmarks_to_features

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "alphabet_model.pkl"
VIDEO_DIR = ROOT / "outputs" / "videos"
MIN_CONFIDENCE = 0.70


def main():
    if not MODEL_PATH.exists():
        print("No model found. Collect data, then run train_alphabet_model.py.")
        return
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    mp, detector = create_detector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    VIDEO_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    output_path = VIDEO_DIR / f"alphabet_prediction_{timestamp}.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             30, (width, height))
    if not writer.isOpened():
        print(f"Cannot create video: {output_path}")
        detector.close()
        cap.release()
        return

    history, timestamp_ms = deque(maxlen=7), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            timestamp_ms += 33
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
            )
            draw_landmarks(frame, result)
            text, confidence = "Show a sign", 0.0
            if result.hand_landmarks:
                probabilities = model.predict_proba([landmarks_to_features(result)])[0]
                index = int(np.argmax(probabilities))
                confidence = float(probabilities[index])
                history.append(model.classes_[index] if confidence >= MIN_CONFIDENCE else "?")
                stable = max(set(history), key=history.count) if history else "?"
                text = stable if stable != "?" else "Not confident"
            else:
                history.clear()
            cv2.putText(frame, f"Alphabet: {text}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0) if confidence >= MIN_CONFIDENCE else (0, 0, 255), 2)
            cv2.putText(frame, f"Confidence: {confidence:.0%}", (15, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, "q: quit", (15, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow("ASL Alphabet Recognition", frame)
            writer.write(frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        writer.release()
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Saved video: {output_path}")


if __name__ == "__main__":
    main()
