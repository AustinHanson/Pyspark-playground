"""Tests for SHAP aggregation."""

from __future__ import annotations

from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.leaf_clustering import (
    cluster_leaf_vectors,
    extract_leaf_vectors,
)
from error_shap_validator.shap_aggregation import (
    aggregate_cluster_shap,
    explode_shap_columns,
)
from error_shap_validator.shap_strategy import SHAPStrategy


def _prepare(df, features, model_type, error_metric, label_col="label"):
    enriched = compute_error_target(
        df, label_col, "prediction", model_type, error_metric
    )
    rf_res = train_error_rf(
        enriched, features, model_type, error_metric, n_trees=10, max_depth=3
    )
    leaves = extract_leaf_vectors(rf_res.enriched_df, features, rf_res.model)
    clustered, _ = cluster_leaf_vectors(leaves, "_leaf_vector", n_clusters=3, seed=42)
    strategy = SHAPStrategy(strategy="distributed_udf", background_size=60)
    shap_df = strategy.compute_shap_values(clustered, features, rf_res.model)
    return shap_df


def test_explode_columns(regression_df, regression_features):
    df = _prepare(regression_df, regression_features, "regression", "absolute_residual")
    df = explode_shap_columns(df, regression_features)
    for f in regression_features:
        assert f"_shap_{f}" in df.columns


def test_aggregate_cluster_shap(balanced_classification_df, classification_features):
    df = _prepare(
        balanced_classification_df,
        classification_features,
        "classification",
        "probability_error",
    )
    df = explode_shap_columns(df, classification_features)
    agg_df, stats = aggregate_cluster_shap(
        df, classification_features, label_col="label"
    )
    assert agg_df.count() >= 1
    assert stats
    assert {s.cluster_id for s in stats}
    seen_features = {s.feature for s in stats}
    assert seen_features == set(classification_features)
    for s in stats:
        assert -1.0 <= s.bias_contribution <= 1.0
        # Class divergence is non-negative.
        assert s.class_divergence >= 0.0
