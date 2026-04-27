"""End-to-end integration test on the regression and balanced classification fixtures."""
from __future__ import annotations

import pytest

from error_shap_validator.framework import (
    ErrorSHAPValidationFramework,
    run_full_mrm_validation,
)


def test_end_to_end_regression(regression_df, regression_features):
    fw = ErrorSHAPValidationFramework(
        model_type="regression",
        error_metric="absolute_residual",
        n_trees=20,
        max_depth=4,
        n_clusters=4,
        shap_strategy="distributed_udf",
        shap_background_size=80,
        verbose=False,
    )
    report = fw.run_full_validation(
        regression_df, regression_features, "label", "prediction"
    )
    assert report.findings
    assert report.n_clusters == 4
    assert report.total_observations == regression_df.count()
    # Severity ranks are sequential 1..N.
    ranks = sorted(f.severity_rank for f in report.findings)
    assert ranks == list(range(1, len(ranks) + 1))
    # Observation counts across clusters sum to total.
    assert sum(f.profile.n_obs for f in report.findings) == report.total_observations
    # Each finding has top drivers and a recommendation.
    for f in report.findings:
        assert f.top_drivers
        assert f.recommendation
        assert f.root_cause_summary

    # Pandas export round-trips successfully.
    pdf = fw.export_findings_to_pandas()
    assert not pdf.empty
    assert "fn_concentration_pct" in pdf.columns
    assert "class_shap_divergence" in pdf.columns

    # Console report renders without exceptions.
    text = fw.generate_validation_report(width=120)
    assert "Executive Summary" in text


def test_end_to_end_classification(balanced_classification_df, classification_features):
    out = run_full_mrm_validation(
        balanced_classification_df,
        classification_features,
        "label",
        "prediction",
        model_type="classification",
        error_metric="probability_error",
        n_clusters=3,
        shap_strategy="distributed_udf",
    )
    report = out["report"]
    assert report.model_type == "classification"
    # FN/FP totals across profiles match report-level totals.
    fn = sum(f.profile.false_negatives for f in report.findings)
    fp = sum(f.profile.false_positives for f in report.findings)
    assert fn == report.total_false_negatives
    assert fp == report.total_false_positives


def test_get_cluster_data(regression_df, regression_features):
    fw = ErrorSHAPValidationFramework(
        model_type="regression",
        error_metric="absolute_residual",
        n_trees=15,
        max_depth=3,
        n_clusters=3,
        shap_strategy="distributed_udf",
        shap_background_size=60,
        verbose=False,
    )
    report = fw.run_full_validation(regression_df, regression_features, "label", "prediction")
    cid = report.findings[0].cluster_id
    sub = fw.get_cluster_data(cid)
    assert sub.count() == report.findings[0].profile.n_obs
