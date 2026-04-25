"""Structured output dataclasses for the error diagnosis pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class FeatureDiagnostic:
    """Per-feature diagnostic produced by Layer 6.

    A feature is flagged *problematic* when its error-RF importance is high
    **and** it correlates with the residual bias direction, **or** when the
    primary model demonstrably underweights it relative to the error RF.
    """

    feature_name: str
    error_rf_importance: float
    # None when no primary model was supplied
    primary_model_importance: Optional[float]
    # error_rf_importance minus primary model reliance; positive → underweighted
    importance_mismatch_score: float
    # mean raw SHAP value for error prediction across all sampled observations
    mean_shap_error: float
    # "increases_error" | "decreases_error" | "neutral"
    shap_direction: str
    # Pearson r between per-observation SHAP and signed residual
    bias_contribution: float
    is_problematic: bool
    # Human-readable explanation of why the feature was flagged, or None
    problematic_reason: Optional[str]


@dataclass
class ClusterFinding:
    """Full profile of one error neighbourhood produced by Layers 4-7."""

    cluster_id: int
    size: int
    fraction_of_data: float

    # Layer 4 statistics
    mean_error: float
    median_error: float
    p95_error: float
    mean_signed_residual: float
    # "overestimate" | "underestimate" | "balanced"
    bias_direction: str
    # Classification only; None for regression
    false_positive_rate: Optional[float]
    false_negative_rate: Optional[float]

    # Layer 5 / 6 SHAP
    # Top features ordered by mean |SHAP| for error RF
    top_error_features: List[str]
    # feature → mean SHAP value explaining error RF predictions
    shap_profile: Dict[str, float]
    # feature → mean SHAP value explaining primary model predictions (dual SHAP)
    primary_shap_profile: Optional[Dict[str, float]]

    # Layer 7
    severity_score: float           # 0–1
    root_cause_summary: str
    recommendations: List[str]
    # Cluster IDs whose SHAP profiles are cosine-similar to this one
    related_clusters: List[int]


@dataclass
class ValidationReport:
    """Top-level object returned by ErrorDiagnosisPipeline.fit_transform()."""

    task_type: str                  # "classification" | "regression"
    n_observations: int
    n_features: int
    n_clusters: int
    feature_names: List[str]

    global_mean_error: float
    # feature → error-RF importance (global, before clustering)
    global_error_rf_importances: Dict[str, float]

    # Sorted by severity (highest first)
    cluster_findings: List[ClusterFinding]
    feature_diagnostics: List[FeatureDiagnostic]

    # Shape (n_clusters, n_clusters); None when SHAP is unavailable
    cluster_similarity_matrix: Optional[np.ndarray]

    # "overestimate" | "underestimate" | "balanced" across the full dataset
    overall_bias_direction: str
    summary: str
