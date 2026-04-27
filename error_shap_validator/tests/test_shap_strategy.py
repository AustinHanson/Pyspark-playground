"""Tests for SHAP backend selection and full-population SHAP computation."""

from __future__ import annotations

import pytest

from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.shap_strategy import (
    SHAP_VALUES_COL,
    SHAPStrategy,
    detect_backend,
)


def test_detect_backend_auto():
    backend = detect_backend("auto")
    assert backend in ("native_shap", "synapse", "distributed_udf")


def test_detect_backend_invalid():
    with pytest.raises(ValueError):
        detect_backend("not_a_strategy")


def test_distributed_udf_full_population(regression_df, regression_features):
    df = compute_error_target(
        regression_df, "label", "prediction", "regression", "absolute_residual"
    )
    res = train_error_rf(
        df,
        regression_features,
        "regression",
        "absolute_residual",
        n_trees=10,
        max_depth=3,
    )
    strategy = SHAPStrategy(strategy="distributed_udf", background_size=80)
    assert strategy.resolved_backend == "distributed_udf"
    out = strategy.compute_shap_values(res.enriched_df, regression_features, res.model)
    # Every input row has SHAP attached — no row sampling.
    assert out.count() == res.enriched_df.count()
    sample = out.select(SHAP_VALUES_COL).take(1)[0][SHAP_VALUES_COL]
    assert len(sample) == len(regression_features)


def test_shap_values_array_length_matches_features(
    balanced_classification_df, classification_features
):
    df = compute_error_target(
        balanced_classification_df,
        "label",
        "prediction",
        "classification",
        "probability_error",
    )
    res = train_error_rf(
        df,
        classification_features,
        "classification",
        "probability_error",
        n_trees=10,
        max_depth=3,
    )
    strategy = SHAPStrategy(strategy="distributed_udf", background_size=80)
    out = strategy.compute_shap_values(
        res.enriched_df, classification_features, res.model
    )
    sample = out.select(SHAP_VALUES_COL).take(3)
    for row in sample:
        assert len(row[SHAP_VALUES_COL]) == len(classification_features)
