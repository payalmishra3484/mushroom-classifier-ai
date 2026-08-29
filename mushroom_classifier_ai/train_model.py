"""Train the Mushroom Classifier.

The training code is intentionally self-contained so it can be run locally or in
Streamlit Cloud without fragile preprocessing artifacts.
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mushrooms.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "mushroom_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

TARGET = "class"


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = list(X.columns)
    preprocessor = ColumnTransformer(
        transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="drop",
    )
    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def train() -> dict:
    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset")

    X = df.drop(columns=[TARGET]).astype(str)
    y = df[TARGET].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    labels = ["e", "p"]
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, predictions, labels=labels).tolist()

    metrics = {
        "dataset_rows": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm,
        "features": list(X.columns),
        "model": "Random Forest + One-Hot Encoding",
        "random_state": 42,
    }

    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
