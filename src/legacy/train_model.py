"""
train_model.py
SignBridge AI — Training Script

Loads the dataset/<GESTURE>/<person>_<n>.npy files produced by
collect_data.py, pads/truncates every sequence to a fixed length,
and trains an LSTM + Attention classifier.

Run:
    python train_model.py

Requires: tensorflow, scikit-learn, numpy
"""

import os
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    Attention, Bidirectional, Dense, Dropout, GlobalAveragePooling1D,
    Input, LSTM, Masking,
)

from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "legacy" / "dataset"
MAX_FRAMES = 60          # every sample is padded/truncated to this length
NUM_FEATURES = 126       # 2 hands x 21 landmarks x 3 coords
MODEL_OUT = ROOT / "models" / "legacy_signbridge_model.h5"
LABELS_OUT = ROOT / "models" / "legacy_label_classes.pkl"


def load_dataset():
    """Walk dataset/<GESTURE>/*.npy and load every sequence + its label."""
    X, y = [], []
    gestures = sorted(
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(DATASET_DIR / d)
    )

    for gesture in gestures:
        gesture_path = DATASET_DIR / gesture
        for fname in os.listdir(gesture_path):
            if not fname.endswith(".npy"):
                continue
            seq = np.load(gesture_path / fname)  # (frames, 126)
            X.append(seq)
            y.append(gesture)

    return X, y, gestures


def build_model(num_classes):
    inp = Input(shape=(MAX_FRAMES, NUM_FEATURES))

    # Ignore padded (all-zero) frames so short gestures aren't diluted
    # by padding when they're mixed with longer ones in a batch.
    x = Masking(mask_value=0.0)(inp)

    x = Bidirectional(LSTM(256, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)

    attn_out = Attention()([x, x])
    x = GlobalAveragePooling1D()(attn_out)

    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inp, out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    print("Loading dataset...")
    X, y, gestures = load_dataset()
    print(f"Found {len(X)} samples across {len(gestures)} gestures: {gestures}")

    if len(X) == 0:
        print("No data found. Run collect_data.py first.")
        return

    X_padded = pad_sequences(
        X, maxlen=MAX_FRAMES, dtype="float32", padding="post", truncating="post"
    )

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)

    X_train, X_val, y_train, y_val = train_test_split(
        X_padded, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
    )

    model = build_model(num_classes=len(le.classes_))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=32,
        callbacks=callbacks,
    )

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_OUT, "wb") as f:
        pickle.dump(list(le.classes_), f)

    print(f"\nTraining complete.")
    print(f"Model saved to:  {MODEL_OUT}")
    print(f"Labels saved to: {LABELS_OUT}")


if __name__ == "__main__":
    main()
