"""Prediction logic for the Wine classifier. Contains no Streamlit code."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "wine_pipeline.joblib"
INFO_PATH = BASE_DIR / "model" / "model_info.json"
LOW_CONFIDENCE = 0.70


class InputError(ValueError):
    """Raised when the input does not match the features the model expects."""


def load_artifacts(model_path: Path = MODEL_PATH, info_path: Path = INFO_PATH):
    """Load the saved pipeline and its metadata (feature names, ranges, classes)."""
    pipeline = joblib.load(model_path)
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    return pipeline, info


def check_columns(df: pd.DataFrame, feature_names: list[str]) -> None:
    """Raise a clear error if any required column is missing."""
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise InputError("Missing column(s): " + ", ".join(missing))


def out_of_range_features(df: pd.DataFrame, info: dict) -> dict[str, list[int]]:
    """Map each feature to the row positions whose value is outside the training range."""
    problems = {}
    for col in info["feature_names"]:
        low, high = info["feature_min"][col], info["feature_max"][col]
        bad = [i for i, v in enumerate(df[col]) if v < low or v > high]
        if bad:
            problems[col] = bad
    return problems


def predict_frame(df: pd.DataFrame, pipeline, info: dict) -> pd.DataFrame:
    """Return the predicted class, the probability of each class and a low-confidence flag."""
    check_columns(df, info["feature_names"])
    try:
        X = df[info["feature_names"]].astype(float)
    except (TypeError, ValueError) as exc:
        raise InputError("All feature values must be numbers.") from exc
    if X.isna().any().any():
        raise InputError("Some feature values are missing.")

    classes = info["class_names"]
    proba = pipeline.predict_proba(X)

    result = pd.DataFrame(
        proba, columns=[f"prob_{c}" for c in classes], index=df.index
    )
    result.insert(0, "predicted_class", [classes[i] for i in proba.argmax(axis=1)])
    result["max_probability"] = proba.max(axis=1)
    result["low_confidence"] = result["max_probability"] < LOW_CONFIDENCE
    return result


def predict_one(values: dict, pipeline, info: dict) -> pd.Series:
    """Predict for a single sample given as {feature_name: value}."""
    row = pd.DataFrame([values], columns=info["feature_names"])
    return predict_frame(row, pipeline, info).iloc[0]