"""Tests for error-predicting RF training."""
from __future__ import annotations

from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.regression import RandomForestRegressionModel

from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target


def test_regression_error_rf(regression_df, regression_features):
    df = compute_error_target(
        regression_df, "label", "prediction", "regression", "absolute_residual"
    )
    res = train_error_rf(
        df, regression_features, "regression", "absolute_residual",
        n_trees=20, max_depth=4,
    )
    assert isinstance(res.model, RandomForestRegressionModel)
    assert not res.is_classifier
    assert "_error_pred" in res.enriched_df.columns
    assert "_error_features" in res.enriched_df.columns
    assert len(res.feature_importances) == len(regression_features)
    importances = [v for _, v in res.feature_importances]
    # Importances normalize to ~1
    assert sum(importances) == pytest.approx(1.0, rel=1e-3) if importances else True


def test_classification_misclassification_error_rf(balanced_classification_df, classification_features):
    df = compute_error_target(
        balanced_classification_df,
        "label",
        "prediction",
        "classification",
        "misclassification",
        min_error_prevalence=0.0,
    )
    res = train_error_rf(
        df, classification_features, "classification", "misclassification",
        n_trees=15, max_depth=4,
    )
    assert isinstance(res.model, RandomForestClassificationModel)
    assert res.is_classifier
    assert "_error_pred" in res.enriched_df.columns
    rows = res.enriched_df.select("_error_pred").take(10)
    for r in rows:
        assert 0.0 <= r["_error_pred"] <= 1.0


def test_probability_error_uses_regressor(balanced_classification_df, classification_features):
    df = compute_error_target(
        balanced_classification_df,
        "label",
        "prediction",
        "classification",
        "probability_error",
    )
    res = train_error_rf(
        df, classification_features, "classification", "probability_error",
        n_trees=15, max_depth=4,
    )
    # probability_error is continuous => regressor, not classifier.
    assert isinstance(res.model, RandomForestRegressionModel)


import pytest  # noqa: E402  (used by pytest.approx above)
