"""Tests for predict.py. Run them from the Week3_Tuning_Deployment folder with: pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

# Make predict.py importable when pytest runs from the project folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import predict  # noqa: E402


@pytest.fixture(scope="module")
def artifacts():
    """Load the saved pipeline and metadata once for all tests."""
    return predict.load_artifacts()


@pytest.fixture(scope="module")
def midpoint_sample(artifacts):
    """A valid sample: the middle of each feature's training range."""
    _, info = artifacts
    return {
        name: (info["feature_min"][name] + info["feature_max"][name]) / 2
        for name in info["feature_names"]
    }


def test_valid_input_returns_a_known_class(artifacts, midpoint_sample):
    pipeline, info = artifacts
    result = predict.predict_one(midpoint_sample, pipeline, info)
    assert result["predicted_class"] in info["class_names"]


def test_probabilities_sum_to_one(artifacts, midpoint_sample):
    pipeline, info = artifacts
    result = predict.predict_one(midpoint_sample, pipeline, info)
    probs = [result[f"prob_{c}"] for c in info["class_names"]]
    assert abs(sum(probs) - 1.0) < 1e-6


def test_missing_column_raises_clear_error(artifacts, midpoint_sample):
    pipeline, info = artifacts
    df = pd.DataFrame([midpoint_sample]).drop(columns=[info["feature_names"][0]])
    with pytest.raises(predict.InputError, match="Missing column"):
        predict.predict_frame(df, pipeline, info)

def test_non_numeric_value_raises_error(artifacts, midpoint_sample):
    pipeline, info = artifacts
    bad = dict(midpoint_sample)
    bad[info["feature_names"][0]] = "not a number"
    with pytest.raises(predict.InputError):
        predict.predict_one(bad, pipeline, info)


def test_out_of_range_value_is_detected(artifacts, midpoint_sample):
    _, info = artifacts
    first = info["feature_names"][0]
    df = pd.DataFrame([midpoint_sample])
    df.loc[0, first] = info["feature_max"][first] * 10
    problems = predict.out_of_range_features(df, info)
    assert first in problems