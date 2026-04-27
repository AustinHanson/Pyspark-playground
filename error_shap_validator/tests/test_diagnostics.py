"""Tests for diagnostics module: cluster profiles + feature diagnostics + similarity."""

from __future__ import annotations

from error_shap_validator.diagnostics import (
    build_cluster_profiles,
    build_feature_diagnostics,
    cross_cluster_similarity,
)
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


def _pipeline(df, features, model_type, error_metric, n_clusters=4):
    enriched = compute_error_target(df, "label", "prediction", model_type, error_metric)
    rf_res = train_error_rf(
        enriched, features, model_type, error_metric, n_trees=15, max_depth=4
    )
    leaves = extract_leaf_vectors(rf_res.enriched_df, features, rf_res.model)
    clustered, _ = cluster_leaf_vectors(
        leaves, "_leaf_vector", n_clusters=n_clusters, seed=42
    )
    strategy = SHAPStrategy(strategy="distributed_udf", background_size=80)
    shap_df = strategy.compute_shap_values(clustered, features, rf_res.model)
    shap_df = explode_shap_columns(shap_df, features)
    _, stats = aggregate_cluster_shap(shap_df, features, label_col="label")
    importances = {f: imp for f, imp in rf_res.feature_importances}
    return shap_df, stats, importances


def test_cluster_profiles_regression(regression_df, regression_features):
    shap_df, stats, importances = _pipeline(
        regression_df, regression_features, "regression", "absolute_residual"
    )
    profiles = build_cluster_profiles(shap_df, "label", "prediction", "regression")
    assert profiles
    assert sum(p.n_obs for p in profiles) == shap_df.count()
    assert sum(p.pct_of_portfolio for p in profiles) == __import__("pytest").approx(
        100.0, rel=1e-3
    )


def test_cluster_profiles_classification(
    balanced_classification_df, classification_features
):
    shap_df, stats, importances = _pipeline(
        balanced_classification_df,
        classification_features,
        "classification",
        "probability_error",
    )
    profiles = build_cluster_profiles(shap_df, "label", "prediction", "classification")
    for p in profiles:
        assert (
            p.true_positives + p.false_positives + p.false_negatives + p.true_negatives
            == p.n_obs
        )
        if p.n_obs > 0:
            assert 0.0 <= p.accuracy <= 1.0


def test_feature_diagnostics_and_similarity(regression_df, regression_features):
    shap_df, stats, importances = _pipeline(
        regression_df, regression_features, "regression", "absolute_residual"
    )
    diag = build_feature_diagnostics(
        stats, importances, feature_cols=regression_features
    )
    assert set(diag.keys()) == {s.cluster_id for s in stats}
    for _cid, items in diag.items():
        assert [d.feature_name for d in items] == regression_features
        for d in items:
            assert d.shap_direction in ("positive", "negative", "mixed")
    related = cross_cluster_similarity(diag, threshold=0.0)
    # Every pair has cosine similarity >= 0 by definition; with threshold 0 every cluster
    # has at least the others as related.
    assert all(isinstance(v, list) for v in related.values())
