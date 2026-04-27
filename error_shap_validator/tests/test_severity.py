"""Tests for severity scoring and recommendation generation."""

from __future__ import annotations

from error_shap_validator.models import (
    ClusterFinding,
    ClusterProfile,
    FeatureDiagnostic,
)
from error_shap_validator.severity import (
    build_executive_summary,
    compute_severity,
    detect_systemic_issues,
    generate_recommendation,
    generate_root_cause_summary,
    rank_findings,
)


def _profile(cid: int, fn_pct: float = 0.0) -> ClusterProfile:
    return ClusterProfile(
        cluster_id=cid,
        n_obs=1000,
        pct_of_portfolio=10.0,
        mean_error=0.5,
        median_error=0.4,
        p95_error=1.0,
        std_error=0.2,
        mean_actual=0.5,
        mean_predicted=0.7,
        bias=0.2,
        positive_class_count=200,
        positive_class_rate=0.2,
        false_negatives=50,
        true_positives=10,
        true_negatives=900,
        false_positives=40,
        accuracy=0.9,
        precision=0.2,
        recall=0.16,
        fn_rate_vs_portfolio=fn_pct,
    )


def _driver(name: str, **kwargs) -> FeatureDiagnostic:
    base = dict(
        feature_name=name,
        mean_shap=0.0,
        std_shap=0.1,
        mean_abs_shap=0.05,
        shap_direction="mixed",
        error_rf_importance=0.05,
        primary_model_reliance=0.05,
        mismatch_score=0.0,
        bias_contribution=0.0,
        is_problematic=False,
        diagnosis="",
        shap_mean_positive_class=0.0,
        shap_mean_negative_class=0.0,
        class_shap_divergence=0.0,
    )
    base.update(kwargs)
    return FeatureDiagnostic(**base)


def test_severity_classification_weights_fn():
    p_low_fn = _profile(0, fn_pct=0.0)
    p_high_fn = _profile(1, fn_pct=50.0)
    s_low = compute_severity(
        p_low_fn, portfolio_mean_error=0.5, has_classification=True
    )
    s_high = compute_severity(
        p_high_fn, portfolio_mean_error=0.5, has_classification=True
    )
    assert s_high > s_low


def test_severity_regression_no_fn_term():
    p = _profile(0)
    score = compute_severity(p, portfolio_mean_error=0.5, has_classification=False)
    assert score > 0


def test_rank_findings_assigns_sequential_ranks():
    findings = [
        ClusterFinding(
            cluster_id=i,
            profile=_profile(i, fn_pct=10.0 * i),
            severity_score=0.0,
            severity_rank=0,
        )
        for i in range(4)
    ]
    findings[2].severity_score = 5.0
    findings[0].severity_score = 1.0
    findings[1].severity_score = 0.5
    findings[3].severity_score = 0.1
    ranked = rank_findings(findings)
    assert [f.severity_rank for f in ranked] == [1, 2, 3, 4]
    assert ranked[0].cluster_id == 2  # highest score


def test_recommendation_high_priority_critical_fn():
    p = _profile(0, fn_pct=40.0)
    rec = generate_recommendation(
        p, drivers=[], severity_score=2.0, related_clusters=[], has_classification=True
    )
    assert "HIGH" in rec
    assert "CRITICAL" in rec


def test_root_cause_summary_includes_classification_signals():
    p = _profile(0, fn_pct=25.0)
    drivers = [
        _driver("f1", bias_contribution=0.5, error_rf_importance=0.2),
        _driver("f2", mismatch_score=0.2),
        _driver("f3", class_shap_divergence=0.1, is_problematic=True),
    ]
    summary = generate_root_cause_summary(
        p, drivers, related_clusters=[1], has_classification=True
    )
    assert "Cluster 0" in summary
    assert "false negatives" in summary.lower()


def test_systemic_issues_global_mismatches():
    findings = [
        ClusterFinding(
            cluster_id=0,
            profile=_profile(0, fn_pct=30.0),
            severity_score=2.0,
            severity_rank=1,
        )
    ]
    issues = detect_systemic_issues(
        global_mismatches={"f1": 0.2, "f2": 0.0},
        findings=findings,
        has_classification=True,
    )
    assert any("Globally under-weighted" in s for s in issues)
    assert any("False-negative concentration" in s for s in issues)


def test_executive_summary_contains_counts():
    findings = [
        ClusterFinding(
            cluster_id=0,
            profile=_profile(0, fn_pct=25.0),
            severity_score=1.5,
            severity_rank=1,
        ),
        ClusterFinding(
            cluster_id=1, profile=_profile(1), severity_score=0.7, severity_rank=2
        ),
    ]
    summary = build_executive_summary(
        findings=findings,
        total_obs=2000,
        has_classification=True,
        portfolio_mean_error=0.4,
        positive_class_total=400,
        total_fn=120,
        total_fp=80,
    )
    assert "HIGH" in summary
    assert "MODERATE" in summary
    assert "FN concentration" in summary
