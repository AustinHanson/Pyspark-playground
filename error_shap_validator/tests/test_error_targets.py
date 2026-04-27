"""Tests for the error_targets module."""

from __future__ import annotations

import math

import pytest
from pyspark.sql import functions as F

from error_shap_validator.error_targets import (
    LOGLOSS_EPS,
    compute_error_target,
    describe_metrics,
    is_classification_misclassification,
)


def test_absolute_residual(regression_df):
    out = compute_error_target(
        regression_df, "label", "prediction", "regression", "absolute_residual"
    )
    assert "_error_target" in out.columns
    assert "_signed_residual" in out.columns
    rows = out.select("label", "prediction", "_error_target", "_signed_residual").take(
        50
    )
    for r in rows:
        assert r["_error_target"] == pytest.approx(
            abs(r["label"] - r["prediction"]), rel=1e-9
        )
        assert r["_signed_residual"] == pytest.approx(
            r["prediction"] - r["label"], rel=1e-9
        )


def test_squared_residual(regression_df):
    out = compute_error_target(
        regression_df, "label", "prediction", "regression", "squared_residual"
    )
    rows = out.select("label", "prediction", "_error_target").take(20)
    for r in rows:
        diff = r["label"] - r["prediction"]
        assert r["_error_target"] == pytest.approx(diff * diff, rel=1e-9)


def test_probability_error(balanced_classification_df):
    out = compute_error_target(
        balanced_classification_df,
        "label",
        "prediction",
        "classification",
        "probability_error",
    )
    rows = out.select("label", "prediction", "_error_target").take(20)
    for r in rows:
        assert r["_error_target"] == pytest.approx(
            abs(r["prediction"] - r["label"]), rel=1e-9
        )


def test_logloss(balanced_classification_df):
    out = compute_error_target(
        balanced_classification_df,
        "label",
        "prediction",
        "classification",
        "logloss",
    )
    rows = out.select("label", "prediction", "_error_target").take(20)
    for r in rows:
        p = max(min(r["prediction"], 1 - LOGLOSS_EPS), LOGLOSS_EPS)
        expected = -(r["label"] * math.log(p) + (1 - r["label"]) * math.log(1 - p))
        assert r["_error_target"] == pytest.approx(expected, rel=1e-6)


def test_misclassification_prevalence_guard(balanced_classification_df):
    # Force a near-perfect predictor by overwriting prediction = label.
    df = balanced_classification_df.withColumn(
        "prediction", F.col("label").cast("double")
    )
    with pytest.raises(ValueError, match="prevalence"):
        compute_error_target(
            df,
            "label",
            "prediction",
            "classification",
            "misclassification",
            min_error_prevalence=0.05,
        )


def test_invalid_metric(regression_df):
    with pytest.raises(ValueError):
        compute_error_target(
            regression_df, "label", "prediction", "regression", "not_a_metric"
        )


def test_invalid_model_type(regression_df):
    with pytest.raises(ValueError):
        compute_error_target(
            regression_df, "label", "prediction", "ranking", "absolute_residual"
        )


def test_helpers():
    assert is_classification_misclassification("classification", "misclassification")
    assert not is_classification_misclassification("regression", "absolute_residual")
    assert isinstance(list(describe_metrics()), list)
