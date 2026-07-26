"""Train the static ASL alphabet classifier from alphabet_dataset/<LETTER>/*.npy."""

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "alphabet"
MODEL_OUT = ROOT / "models" / "alphabet_model.pkl"


def load_data():
    features, labels = [], []
    for directory in sorted(DATA_DIR.iterdir() if DATA_DIR.exists() else []):
        if not directory.is_dir():
            continue
        for sample in directory.glob("*.npy"):
            vector = np.load(sample).astype(np.float32)
            if vector.shape == (126,) and np.any(vector):
                features.append(vector)
                labels.append(directory.name)
    return np.asarray(features), np.asarray(labels)


def main():
    X, y = load_data()
    labels, counts = np.unique(y, return_counts=True) if len(y) else ([], [])
    if len(labels) < 2 or any(count < 20 for count in counts):
        print("Collect at least 20 samples for each of two or more letters first.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=400, max_features="sqrt", min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    model.fit(X_train, y_train)
    print(f"Validation accuracy: {model.score(X_test, y_test):.1%}")
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_OUT.open("wb") as file:
        pickle.dump(model, file)
    print(f"Saved {MODEL_OUT}")


if __name__ == "__main__":
    main()
