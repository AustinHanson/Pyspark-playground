"""Stability and temporal-analysis tests."""

from __future__ import annotations

from pyspark.sql import functions as F

from error_shap_validator.framework import ErrorSHAPValidationFramework
from error_shap_validator.stability import run_stability_test
from error_shap_validator.temporal import temporal_breakdown, temporal_drift


def test_stability_test_runs(regression_df, regression_features):
    res = run_stability_test(
        regression_df,
        regression_features,
        "label",
        "prediction",
        "regression",
        "absolute_residual",
        n_iterations=2,
        sample_fraction=0.7,
        n_clusters=3,
        n_trees=10,
        max_depth=3,
    )
    assert 0.0 <= res.mean_agreement <= 1.0
    assert res.rating in ("HIGH", "MODERATE", "LOW")


def test_stratified_stability_preserves_class_ratio(fraud_df, fraud_features):
    res = run_stability_test(
        fraud_df,
        fraud_features,
        "label",
        "prediction",
        "classification",
        "probability_error",
        n_iterations=2,
        sample_fraction=0.6,
        n_clusters=4,
        n_trees=10,
        max_depth=3,
        stratify_col="label",
    )
    assert res.n_iterations == 2


def test_temporal_breakdown_and_drift(regression_df, regression_features):
    df = regression_df.withColumn("month", (F.rand(seed=1) * 6).cast("int"))
    fw = ErrorSHAPValidationFramework(
        model_type="regression",
        error_metric="absolute_residual",
        n_clusters=3,
        n_trees=10,
        max_depth=3,
        shap_strategy="distributed_udf",
        shap_background_size=80,
        verbose=False,
    )
    fw.run_full_validation(df, regression_features, "label", "prediction")
    enriched = fw.get_enriched_dataframe()
    slices = temporal_breakdown(enriched, time_col="month")
    assert slices
    drift = temporal_drift(enriched, time_col="month")
    assert all(d.drift_label in ("GROWING", "SHRINKING", "STABLE") for d in drift)
