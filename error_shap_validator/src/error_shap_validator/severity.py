"""Severity scoring, root cause synthesis, and recommendation generation.

The severity formula is deliberately weighted toward false-negative
concentration. For fraud workloads a small cluster that hoovers up the
bulk of missed fraud is the single most dangerous failure mode in the
model and must outrank larger but more diffuse error clusters.
"""

from __future__ import annotations

from typing import Dict, List

from error_shap_validator.models import (
    ClusterFinding,
    ClusterProfile,
    FeatureDiagnostic,
)

WEIGHT_ERROR_RATIO = 0.25
WEIGHT_SIZE = 0.15
WEIGHT_BIAS = 0.20
WEIGHT_TAIL = 0.10
WEIGHT_FN = 0.30


def compute_severity(
    profile: ClusterProfile,
    portfolio_mean_error: float,
    has_classification: bool,
) -> float:
    """Return a non-negative severity score for a cluster.

    For regression models the FN-concentration weight is redistributed
    across ``error_ratio`` and ``bias_severity`` (since FN concentration is
    undefined for regression).

    Parameters
    ----------
    profile : ClusterProfile
        Cluster summary statistics.
    portfolio_mean_error : float
        Portfolio-wide mean error.
    has_classification : bool
        True for classification problems.

    Returns
    -------
    float
        Non-negative severity score.
    """
    pme = max(portfolio_mean_error, 1e-9)
    error_ratio = profile.mean_error / pme
    size_weight = profile.pct_of_portfolio / 100.0
    bias_severity = abs(profile.bias) / max(profile.mean_error, 1e-9)
    tail_ratio = profile.p95_error / max(profile.mean_error, 1e-9)

    if has_classification:
        fn_concentration = profile.fn_rate_vs_portfolio / 100.0
        return (
            WEIGHT_ERROR_RATIO * error_ratio
            + WEIGHT_SIZE * size_weight
            + WEIGHT_BIAS * bias_severity
            + WEIGHT_TAIL * tail_ratio
            + WEIGHT_FN * fn_concentration
        )

    half = WEIGHT_FN / 2.0
    return (
        (WEIGHT_ERROR_RATIO + half) * error_ratio
        + WEIGHT_SIZE * size_weight
        + (WEIGHT_BIAS + half) * bias_severity
        + WEIGHT_TAIL * tail_ratio
    )


def rank_findings(findings: List[ClusterFinding]) -> List[ClusterFinding]:
    """Assign 1-based ``severity_rank`` after sorting by severity descending.

    Parameters
    ----------
    findings : list of ClusterFinding
        Findings to rank in place.

    Returns
    -------
    list of ClusterFinding
        Same list, sorted by ``severity_score`` descending with
        ``severity_rank`` populated.
    """
    findings.sort(key=lambda f: f.severity_score, reverse=True)
    for i, f in enumerate(findings, start=1):
        f.severity_rank = i
    return findings


def generate_root_cause_summary(
    profile: ClusterProfile,
    drivers: List[FeatureDiagnostic],
    related_clusters: List[int],
    has_classification: bool,
) -> str:
    """Build a human-readable narrative for one cluster.

    Parameters
    ----------
    profile : ClusterProfile
        Cluster summary statistics.
    drivers : list of FeatureDiagnostic
        Feature diagnostics for this cluster (``top_drivers``).
    related_clusters : list of int
        Other cluster ids whose SHAP signature is similar.
    has_classification : bool
        True for classification problems.

    Returns
    -------
    str
        Multi-sentence summary.
    """
    parts: List[str] = []
    parts.append(
        f"Cluster {profile.cluster_id}: {profile.n_obs:,} obs "
        f"({profile.pct_of_portfolio:.1f}% of portfolio), "
        f"mean error {profile.mean_error:.4f}, p95 {profile.p95_error:.4f}, "
        f"bias {profile.bias:+.4f}."
    )
    if has_classification:
        parts.append(
            f"Confusion: TP={profile.true_positives}, "
            f"FP={profile.false_positives}, "
            f"FN={profile.false_negatives}, TN={profile.true_negatives} "
            f"(precision {profile.precision:.3f}, recall {profile.recall:.3f})."
        )
        if profile.fn_rate_vs_portfolio > 0:
            parts.append(
                f"Holds {profile.fn_rate_vs_portfolio:.1f}% of all portfolio "
                f"false negatives."
            )
        if profile.positive_class_count > 0:
            parts.append(
                f"Positive-class observations: "
                f"{profile.positive_class_count:,} "
                f"({profile.positive_class_rate:.2%})."
            )
    bias_drivers = [d for d in drivers if abs(d.bias_contribution) > 0.3]
    mismatch_drivers = [d for d in drivers if d.mismatch_score > 0.1]
    divergent = [d for d in drivers if d.class_shap_divergence > 0 and d.is_problematic]
    if mismatch_drivers:
        names = ", ".join(d.feature_name for d in mismatch_drivers[:3])
        parts.append(
            f"Error model leans on {names} more than the primary model does — "
            f"these features are likely under-weighted."
        )
    if bias_drivers:
        names = ", ".join(
            f"{d.feature_name}({d.bias_contribution:+.2f})" for d in bias_drivers[:3]
        )
        parts.append(f"Bias drivers: {names}.")
    if divergent:
        names = ", ".join(d.feature_name for d in divergent[:3])
        parts.append(
            f"Class-conditional SHAP divergence on {names} — feature behaves "
            f"differently between actual-positive and actual-negative "
            f"observations inside this cluster."
        )
    if related_clusters:
        parts.append(
            f"Shares root-cause signature with cluster(s) "
            f"{', '.join(str(c) for c in related_clusters)}."
        )
    return " ".join(parts)


def generate_recommendation(
    profile: ClusterProfile,
    drivers: List[FeatureDiagnostic],
    severity_score: float,
    related_clusters: List[int],
    has_classification: bool,
) -> str:
    """Build a prioritised remediation recommendation.

    Parameters
    ----------
    profile : ClusterProfile
        Cluster summary statistics.
    drivers : list of FeatureDiagnostic
        Feature diagnostics for this cluster.
    severity_score : float
        Computed severity score, used to label priority.
    related_clusters : list of int
        Other cluster ids whose SHAP signature is similar.
    has_classification : bool
        True for classification problems.

    Returns
    -------
    str
        Recommendation text starting with a priority label.
    """
    if severity_score > 1.0:
        priority = "HIGH"
    elif severity_score > 0.5:
        priority = "MODERATE"
    else:
        priority = "LOW"

    items: List[str] = [f"Priority: {priority}."]
    bias_drivers = [d for d in drivers if abs(d.bias_contribution) > 0.3]
    mismatch_drivers = [d for d in drivers if d.mismatch_score > 0.1]
    divergent = [d for d in drivers if d.class_shap_divergence > 0 and d.is_problematic]

    if mismatch_drivers:
        items.append(
            "Investigate functional form, interactions, or weighting of "
            + ", ".join(d.feature_name for d in mismatch_drivers[:3])
            + "."
        )
    if bias_drivers:
        items.append(
            "Cap, transform, or apply segment-specific calibration on "
            + ", ".join(d.feature_name for d in bias_drivers[:3])
            + "."
        )
    if divergent:
        items.append(
            "Model may not capture class-specific behaviour for "
            + ", ".join(d.feature_name for d in divergent[:3])
            + "; consider class-aware features or stratified training."
        )
    if has_classification and profile.fn_rate_vs_portfolio > 20.0:
        items.append(
            "CRITICAL: cluster concentrates >20% of all portfolio false "
            "negatives. Develop a segment-specific overlay or secondary "
            "model and re-examine detection thresholds."
        )
    if (
        has_classification
        and profile.true_positives > 0
        and profile.false_positives > 5 * profile.true_positives
    ):
        items.append(
            "FP/TP ratio > 5:1 — model captures noise here; review feature "
            "relevance and consider segment-specific thresholds."
        )
    if related_clusters:
        items.append(
            "Related to cluster(s) "
            f"{', '.join(str(c) for c in related_clusters)} — a single "
            "specification change may resolve multiple zones."
        )
    if profile.pct_of_portfolio > 15.0:
        items.append(
            "Cluster is material (>15% of portfolio); address before model "
            "use approval."
        )
    if len(items) == 1:
        items.append("No specific remediation triggered; monitor.")
    return " ".join(items)


def build_executive_summary(
    findings: List[ClusterFinding],
    total_obs: int,
    has_classification: bool,
    portfolio_mean_error: float,
    positive_class_total: int,
    total_fn: int,
    total_fp: int,
) -> str:
    """Compose the executive summary text for the validation report.

    Parameters
    ----------
    findings : list of ClusterFinding
        Severity-ranked findings.
    total_obs : int
        Total observation count.
    has_classification : bool
        True for classification problems.
    portfolio_mean_error : float
        Portfolio-wide mean error.
    positive_class_total : int
        Count of label = 1 observations.
    total_fn, total_fp : int
        Portfolio-wide confusion counts.

    Returns
    -------
    str
        Executive summary text.
    """
    high = [f for f in findings if f.severity_score > 1.0]
    moderate = [f for f in findings if 0.5 < f.severity_score <= 1.0]
    parts: List[str] = []
    parts.append(
        f"Identified {len(findings)} error clusters across {total_obs:,} "
        f"observations (mean error {portfolio_mean_error:.4f})."
    )
    parts.append(
        f"{len(high)} cluster(s) at HIGH severity, "
        f"{len(moderate)} at MODERATE, "
        f"{len(findings) - len(high) - len(moderate)} at LOW."
    )
    if has_classification:
        parts.append(
            f"Positive class total: {positive_class_total:,}. "
            f"Portfolio FN: {total_fn:,}, FP: {total_fp:,}."
        )
        fn_concentrated = [f for f in findings if f.profile.fn_rate_vs_portfolio > 20.0]
        if fn_concentrated:
            ids = ", ".join(str(f.cluster_id) for f in fn_concentrated)
            parts.append(
                f"FN concentration warning — cluster(s) {ids} each contain "
                f">20% of portfolio false negatives."
            )
    return " ".join(parts)


def detect_systemic_issues(
    global_mismatches: Dict[str, float],
    findings: List[ClusterFinding],
    has_classification: bool,
) -> List[str]:
    """Heuristic detector for issues that span multiple clusters.

    Parameters
    ----------
    global_mismatches : dict of str to float
        Per-feature ``error_rf_importance - primary_reliance``.
    findings : list of ClusterFinding
        Severity-ranked findings.
    has_classification : bool
        True for classification problems.

    Returns
    -------
    list of str
        Zero or more systemic-issue descriptions.
    """
    out: List[str] = []
    sysmismatch = [k for k, v in global_mismatches.items() if v > 0.1]
    if sysmismatch:
        out.append(
            "Globally under-weighted features (error RF importance materially "
            f"exceeds primary reliance): {', '.join(sysmismatch)}"
        )
    if has_classification:
        fn_clusters = [f for f in findings if f.profile.fn_rate_vs_portfolio > 20.0]
        if fn_clusters:
            ids = ", ".join(str(f.cluster_id) for f in fn_clusters)
            out.append(
                f"False-negative concentration in cluster(s) {ids} "
                "indicates a localised detection blind spot."
            )
    high_bias = [
        f
        for f in findings
        if abs(f.profile.bias) / max(f.profile.mean_error, 1e-9) > 0.5
    ]
    if len(high_bias) >= max(2, len(findings) // 3):
        out.append(
            "Bias dominates error in >=1/3 of clusters — model is "
            "systematically miscalibrated rather than randomly noisy."
        )
    return out
