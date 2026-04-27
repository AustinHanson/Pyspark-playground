"""Dataclasses describing validation outputs.

Every public structure returned to the caller is one of these. They are pure
data containers (no behaviour) so they round-trip cleanly through pickle,
JSON exporters, and pandas conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ClusterProfile:
    """Per-cluster summary statistics.

    For classification problems the confusion-matrix counts are populated;
    for regression problems they are left at zero.

    Attributes
    ----------
    cluster_id : int
        Integer identifier assigned by the clustering step.
    n_obs : int
        Number of observations assigned to this cluster.
    pct_of_portfolio : float
        Cluster size as a percentage of total observations.
    mean_error, median_error, p95_error, std_error : float
        Distribution statistics of the error target inside the cluster.
    mean_actual, mean_predicted : float
        Cluster-level means of the label and primary prediction.
    bias : float
        ``mean(predicted - actual)`` inside the cluster.
    positive_class_count : int
        Count of actual-positive observations (classification only).
    positive_class_rate : float
        Share of observations with label = 1 (classification only).
    false_positives, false_negatives, true_positives, true_negatives : int
        Confusion-matrix counts (classification only).
    accuracy, precision, recall : float
        Classification metrics (classification only).
    fn_rate_vs_portfolio : float
        Share of total portfolio false negatives concentrated in this
        cluster, expressed as a percentage. The primary input to severity
        ranking under fraud workloads.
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
    bias: float

    positive_class_count: int = 0
    positive_class_rate: float = 0.0

    false_positives: int = 0
    false_negatives: int = 0
    true_positives: int = 0
    true_negatives: int = 0

    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0

    fn_rate_vs_portfolio: float = 0.0


@dataclass
class FeatureDiagnostic:
    """Per-cluster, per-feature diagnostic.

    Combines error-RF importance with SHAP statistics computed on the FULL
    cluster population (no sampling). ``class_shap_divergence`` flags
    features that behave differently for actual-positive vs actual-negative
    observations inside the same cluster — a common fingerprint of
    class-conditional miscalibration.

    Attributes
    ----------
    feature_name : str
        Feature column name.
    mean_shap, std_shap, mean_abs_shap : float
        SHAP value statistics across the cluster.
    shap_direction : str
        ``"positive"``, ``"negative"``, or ``"mixed"`` depending on the
        share of positive-signed SHAP values.
    error_rf_importance : float
        Normalised error-RF importance for this feature.
    primary_model_reliance : float
        Normalised proxy in ``[0, 1]`` for the primary model's use of the
        feature.
    mismatch_score : float
        ``error_rf_importance - primary_model_reliance``.
    bias_contribution : float
        Correlation of SHAP value with signed residual, clamped to
        ``[-1, 1]``.
    is_problematic : bool
        Whether the diagnostic crossed any of the composite flag thresholds.
    diagnosis : str
        Human-readable description of why the feature was flagged.
    shap_mean_positive_class, shap_mean_negative_class : float
        Mean SHAP value conditioned on actual class.
    class_shap_divergence : float
        ``|shap_mean_positive_class - shap_mean_negative_class|``.
    """

    feature_name: str

    mean_shap: float
    std_shap: float
    mean_abs_shap: float

    shap_direction: str

    error_rf_importance: float
    primary_model_reliance: float
    mismatch_score: float

    bias_contribution: float

    is_problematic: bool = False
    diagnosis: str = ""

    shap_mean_positive_class: float = 0.0
    shap_mean_negative_class: float = 0.0
    class_shap_divergence: float = 0.0


@dataclass
class ClusterFinding:
    """Severity-ranked finding for a single error cluster.

    Attributes
    ----------
    cluster_id : int
        Integer identifier of the cluster.
    profile : ClusterProfile
        Distribution statistics for the cluster.
    severity_score : float
        Non-negative severity score; higher means more concerning.
    severity_rank : int
        1-based rank after sorting by ``severity_score`` descending.
    top_drivers : list of FeatureDiagnostic
        Per-feature diagnostics, sorted by ``mean_abs_shap`` descending.
    root_cause_summary : str
        Human-readable narrative explaining the cluster's failure mode.
    recommendation : str
        Prioritised remediation guidance.
    related_clusters : list of int
        Cluster ids whose mean-SHAP signature is similar to this one.
    stability : dict, optional
        Bootstrap stability information when available.
    """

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
    """Top-level container returned by :py:meth:`run_full_validation`.

    Attributes
    ----------
    findings : list of ClusterFinding
        Cluster findings, severity-ranked.
    global_feature_importances_error_rf : dict of str to float
        Normalised error-RF importances per feature.
    global_importance_mismatches : dict of str to float
        ``error_rf_importance - primary_reliance`` per feature.
    systemic_issues : list of str
        Heuristic issues spanning multiple clusters.
    executive_summary : str
        Short narrative summarising the run.
    model_type : str
        ``"regression"`` or ``"classification"``.
    error_metric : str
        Error metric used to construct the secondary RF target.
    n_clusters : int
        Number of error clusters.
    total_observations : int
        Row count of the input dataset.
    positive_class_total : int
        Count of label = 1 observations (classification only).
    total_false_negatives, total_false_positives : int
        Portfolio-wide confusion counts (classification only).
    """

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
