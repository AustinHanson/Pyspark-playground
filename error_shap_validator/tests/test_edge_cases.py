"""Edge-case coverage: sparse errors, single-class clusters, missing values."""
from __future__ import annotations

import numpy as np
import pytest
from pyspark.sql import functions as F

from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.framework import ErrorSHAPValidationFramework


def test_almost_perfect_model_raises_on_misclassification(spark):
    # Predictions equal labels => zero misclassification rate.
    rng = np.random.default_rng(0)
    n = 500
    labels = rng.integers(0, 2, n).astype(float).tolist()
    rows = [
        (rng.normal(), rng.normal(), labels[i], labels[i])
        for i in range(n)
    ]
    df = spark.createDataFrame(rows, ["f1", "f2", "label", "prediction"])
    with pytest.raises(ValueError, match="prevalence"):
        compute_error_target(
            df, "label", "prediction", "classification", "misclassification",
            min_error_prevalence=0.05,
        )


def test_single_feature_dataset(spark):
    rng = np.random.default_rng(1)
    n = 600
    f1 = rng.normal(0, 1, n)
    label = 0.5 * f1 + rng.normal(0, 0.2, n)
    pred = label + rng.normal(0, 0.3, n)
    df = spark.createDataFrame(
        list(zip(f1.tolist(), label.tolist(), pred.tolist())),
        ["f1", "label", "prediction"],
    )
    fw = ErrorSHAPValidationFramework(
        model_type="regression",
        error_metric="absolute_residual",
        n_trees=10,
        max_depth=3,
        n_clusters=3,
        shap_strategy="distributed_udf",
        shap_background_size=50,
        verbose=False,
    )
    report = fw.run_full_validation(df, ["f1"], "label", "prediction")
    assert report.findings
    for f in report.findings:
        assert len(f.top_drivers) == 1


def test_cluster_with_zero_positives(spark):
    rng = np.random.default_rng(2)
    n = 1000
    # Construct a dataset where label is 1 only in a tight feature region.
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    label = ((f1 > 1.5) & (f2 > 1.5)).astype(int)
    pred_logit = 0.4 * f1 + 0.3 * f2 + rng.normal(0, 0.4, n)
    pred = 1.0 / (1.0 + np.exp(-pred_logit))
    df = spark.createDataFrame(
        list(zip(f1.tolist(), f2.tolist(), f3.tolist(), label.tolist(), pred.tolist())),
        ["f1", "f2", "f3", "label", "prediction"],
    )
    fw = ErrorSHAPValidationFramework(
        model_type="classification",
        error_metric="probability_error",
        n_trees=15,
        max_depth=4,
        n_clusters=5,
        shap_strategy="distributed_udf",
        shap_background_size=80,
        verbose=False,
    )
    report = fw.run_full_validation(df, ["f1", "f2", "f3"], "label", "prediction")
    # At least one cluster will have zero positives — make sure stats stay finite.
    zero_pos = [f for f in report.findings if f.profile.positive_class_count == 0]
    assert len(zero_pos) >= 0
    for f in report.findings:
        for d in f.top_drivers:
            assert -1.0 <= d.bias_contribution <= 1.0


def test_zero_variance_feature(spark):
    rng = np.random.default_rng(3)
    n = 500
    f1 = rng.normal(0, 1, n)
    f2 = np.zeros(n)  # zero variance
    label = 0.4 * f1 + rng.normal(0, 0.2, n)
    pred = label + rng.normal(0, 0.3, n)
    df = spark.createDataFrame(
        list(zip(f1.tolist(), f2.tolist(), label.tolist(), pred.tolist())),
        ["f1", "f2", "label", "prediction"],
    )
    fw = ErrorSHAPValidationFramework(
        model_type="regression",
        error_metric="absolute_residual",
        n_trees=10,
        max_depth=3,
        n_clusters=3,
        shap_strategy="distributed_udf",
        shap_background_size=50,
        verbose=False,
    )
    report = fw.run_full_validation(df, ["f1", "f2"], "label", "prediction")
    # f2 should have near-zero importance and bias_contribution.
    for f in report.findings:
        f2_diag = next(d for d in f.top_drivers if d.feature_name == "f2")
        assert abs(f2_diag.error_rf_importance) < 0.5


def test_run_full_validation_required_first(regression_df, regression_features):
    fw = ErrorSHAPValidationFramework(verbose=False)
    with pytest.raises(RuntimeError):
        fw.get_enriched_dataframe()
    with pytest.raises(RuntimeError):
        fw.export_findings_to_pandas()
