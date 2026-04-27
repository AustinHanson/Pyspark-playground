"""Tests for leaf vector extraction and clustering."""

from __future__ import annotations

from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.leaf_clustering import (
    cluster_leaf_vectors,
    extract_leaf_vectors,
)


def test_extract_leaf_vectors(regression_df, regression_features):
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
    out = extract_leaf_vectors(
        res.enriched_df, regression_features, res.model, out_col="_leaf_vector"
    )
    assert "_leaf_vector" in out.columns
    assert "_leaf_vector_array" in out.columns
    sample = out.select("_leaf_vector_array").take(1)[0]["_leaf_vector_array"]
    assert len(sample) == 10  # n_trees


def test_cluster_leaf_vectors(regression_df, regression_features):
    df = compute_error_target(
        regression_df, "label", "prediction", "regression", "absolute_residual"
    )
    res = train_error_rf(
        df,
        regression_features,
        "regression",
        "absolute_residual",
        n_trees=15,
        max_depth=4,
    )
    out = extract_leaf_vectors(res.enriched_df, regression_features, res.model)
    clustered, model = cluster_leaf_vectors(
        out, "_leaf_vector", n_clusters=4, method="kmeans", seed=42
    )
    assert "_error_cluster" in clustered.columns
    distinct = {
        int(r["_error_cluster"]) for r in clustered.select("_error_cluster").collect()
    }
    assert distinct.issubset({0, 1, 2, 3})
    assert len(distinct) >= 1


def test_bisecting_kmeans(regression_df, regression_features):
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
    out = extract_leaf_vectors(res.enriched_df, regression_features, res.model)
    clustered, _ = cluster_leaf_vectors(
        out, "_leaf_vector", n_clusters=3, method="bisecting", seed=42
    )
    assert "_error_cluster" in clustered.columns
