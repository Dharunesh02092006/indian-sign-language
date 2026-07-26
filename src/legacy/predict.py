"""
predict.py

Real-time sign language prediction from a live camera feed.

Loads a trained signbridge_model.h5 and label_classes.pkl, captures
a sequence of frames, and predicts the gesture.

Usage:
    python predict.py
"""

import os
import pickle
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

sys.path.insert(0, str(Path(__file__).parent))
from hand_utils import extract_landmarks, normalize_frame

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "legacy_signbridge_model.h5"
LABELS_PATH = ROOT / "models" / "legacy_label_classes.pkl"
SEQ_LEN = 60


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}")
        print("Run train_model.py first.")
        return
    if not os.path.exists(LABELS_PATH):
        print(f"Labels not found: {LABELS_PATH}")
        return

    model = load_model(MODEL_PATH)
    with open(LABELS_PATH, "rb") as f:
        classes = pickle.load(f)
    print(f"Loaded model with {len(classes)} classes: {classes}")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    buffer = []
    pred_text = ""
    confidence = 0.0

    print("Predicting. Press 'q' to quit.\n")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        features = normalize_frame(extract_landmarks(result))
        buffer.append(features)

        if len(buffer) > SEQ_LEN:
            buffer.pop(0)

        if len(buffer) >= 20:
            seq = np.array(buffer[-30:], dtype=np.float32)
            seq = pad_sequences([seq], maxlen=SEQ_LEN, dtype="float32",
                                padding="post", truncating="post")
            pred = model.predict(seq, verbose=0)[0]
            idx = np.argmax(pred)
            conf = pred[idx]
            if conf >= 0.7:
                pred_text = classes[idx]
                confidence = conf

        cv2.putText(frame, f"Pred: {pred_text} ({confidence:.2f})",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if confidence >= 0.7 else (0, 0, 255), 2)
        cv2.putText(frame, f"Buffer: {len(buffer)}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("SignBridge - Prediction", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
