"""Tests guarding the framework's fraud-safety invariants.

These tests exist to catch any regression that reintroduces sampling of the
explained population, drops minority-class observations, or fails to surface
concentrated false negatives.
"""
from __future__ import annotations

import math

import pytest
from pyspark.sql import functions as F

from error_shap_validator.framework import ErrorSHAPValidationFramework


@pytest.fixture(scope="module")
def fraud_report(fraud_df, fraud_features):
    fw = ErrorSHAPValidationFramework(
        model_type="classification",
        error_metric="probability_error",
        n_trees=20,
        max_depth=5,
        n_clusters=4,
        shap_strategy="distributed_udf",
        shap_background_size=120,
        verbose=False,
    )
    report = fw.run_full_validation(fraud_df, fraud_features, "label", "prediction")
    return fw, report


def test_no_minority_class_loss(fraud_df, fraud_report):
    fw, report = fraud_report
    expected_pos = fraud_df.filter(F.col("label") == 1).count()
    # Sum of cluster-level positives must equal source positives (no drops anywhere).
    summed = sum(f.profile.positive_class_count for f in report.findings)
    assert summed == expected_pos
    assert report.positive_class_total == expected_pos


def test_cluster_counts_add_up(fraud_df, fraud_report):
    fw, report = fraud_report
    total = sum(f.profile.n_obs for f in report.findings)
    assert total == fraud_df.count()


def test_fn_concentration_detected(fraud_report):
    _, report = fraud_report
    max_fn_pct = max(f.profile.fn_rate_vs_portfolio for f in report.findings)
    # The fraud zone receives a severe under-prediction; expect at least one
    # cluster with a meaningful FN concentration.
    assert max_fn_pct > 20.0


def test_class_conditional_shap_no_nan(fraud_report):
    _, report = fraud_report
    for f in report.findings:
        for d in f.top_drivers:
            # NaN check via x != x (we converted NaN to 0.0 in build_feature_diagnostics).
            assert not (math.isnan(d.shap_mean_positive_class))
            assert not (math.isnan(d.shap_mean_negative_class))
            assert d.class_shap_divergence >= 0.0


def test_severity_ranks_fn_concentrated_cluster_high(fraud_report):
    _, report = fraud_report
    fn_concentrated = max(report.findings, key=lambda f: f.profile.fn_rate_vs_portfolio)
    # FN-concentrated cluster should rank within the top half of clusters.
    assert fn_concentrated.severity_rank <= max(1, len(report.findings) // 2)


def test_executive_summary_mentions_fn_warning(fraud_report):
    _, report = fraud_report
    assert "FN concentration" in report.executive_summary


def test_pandas_export_preserves_positives(fraud_df, fraud_report):
    fw, report = fraud_report
    pdf = fw.export_findings_to_pandas()
    # Distinct cluster ids in the export equal the unique cluster ids in the report.
    assert set(pdf["cluster_id"].unique()) == {f.cluster_id for f in report.findings}
    pos_per_cluster = (
        pdf.drop_duplicates("cluster_id")[["cluster_id", "positive_class_count"]]
        .set_index("cluster_id")["positive_class_count"]
    )
    assert pos_per_cluster.sum() == fraud_df.filter(F.col("label") == 1).count()
