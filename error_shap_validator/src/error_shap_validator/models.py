"""Dataclasses describing validation outputs.

Every public structure returned to the caller is one of these. They are pure
data containers — no behaviour — so they round-trip cleanly through pickle,
JSON exporters, and pandas conversion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ClusterProfile:
    """Per-cluster summary statistics.

    For classification problems the confusion-matrix counts are populated; for
    regression problems they are left at zero.

    The ``fn_rate_vs_portfolio`` field measures what share of total portfolio
    false negatives is concentrated in this cluster. It is the primary input to
    severity ranking under fraud workloads.
    """

    cluster_id: int
    n_obs: int
    pct_of_portfolio: float

    mean_error: float
    median_error: float
    p95_error: float
    std_error: float

    mean_actual: float
    mean_predicted: float
    bias: float  # mean(predicted - actual)

    positive_class_count: int = 0
    positive_class_rate: float = 0.0

    false_positives: int = 0
    false_negatives: int = 0
    true_positives: int = 0
    true_negatives: int = 0

    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0

    fn_rate_vs_portfolio: float = 0.0  # cluster_FN / total_portfolio_FN * 100


@dataclass
class FeatureDiagnostic:
    """Per-cluster, per-feature diagnostic.

    Combines error-RF importance with SHAP statistics computed on the FULL
    cluster population (no sampling). ``class_shap_divergence`` flags features
    that behave differently for actual-positive vs actual-negative observations
    inside the same cluster — a common fingerprint of class-conditional
    miscalibration.
    """

    feature_name: str

    mean_shap: float
    std_shap: float
    mean_abs_shap: float

    shap_direction: str  # "positive" | "negative" | "mixed"

    error_rf_importance: float
    primary_model_reliance: float  # 0..1, normalised proxy for the primary model
    mismatch_score: float  # error_rf_importance - primary_model_reliance

    bias_contribution: float  # corr(shap, signed_residual), clamped [-1, 1]

    is_problematic: bool = False
    diagnosis: str = ""

    shap_mean_positive_class: float = 0.0
    shap_mean_negative_class: float = 0.0
    class_shap_divergence: float = 0.0  # |positive - negative|


@dataclass
class ClusterFinding:
    """Severity-ranked finding for a single error cluster."""

    cluster_id: int
    profile: ClusterProfile
    severity_score: float
    severity_rank: int
    top_drivers: List[FeatureDiagnostic] = field(default_factory=list)
    root_cause_summary: str = ""
    recommendation: str = ""
    related_clusters: List[int] = field(default_factory=list)
    stability: Optional[Dict[str, Any]] = None


@dataclass
class ValidationReport:
    """Top-level container returned by ``run_full_validation``."""

    findings: List[ClusterFinding]
    global_feature_importances_error_rf: Dict[str, float]
    global_importance_mismatches: Dict[str, float]
    systemic_issues: List[str]
    executive_summary: str

    model_type: str
    error_metric: str
    n_clusters: int
    total_observations: int

    positive_class_total: int = 0
    total_false_negatives: int = 0
    total_false_positives: int = 0
