import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "raw" / "wine.csv"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "artifacts" / "wine_logreg.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"


def main() -> None:
    wine = load_wine(as_frame=True)
    df = wine.frame

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    train_df = X_train.copy()
    train_df["target"] = y_train
    test_df = X_test.copy()
    test_df["target"] = y_test

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    clf = Pipeline([
        ("scale", StandardScaler()),
        (
            "log_reg",
            LogisticRegression(max_iter=200, multi_class="auto", random_state=42),
        ),
    ])
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(clf, MODEL_PATH)

    metrics = {
        "accuracy": accuracy,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "classification_report": report,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"Test accuracy: {accuracy:.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
