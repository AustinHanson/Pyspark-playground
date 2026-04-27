"""Bootstrap stability analysis for error clusters.

We measure stability as the average pairwise rate at which two
observations end up in the same cluster across resampled refits. For
fraud workloads naive bootstrapping at 0.5% positive rates produces some
iterations with near-zero positives in some clusters — meaningless
stability for the clusters that matter. The ``stratify_col`` argument
re-samples positives and negatives independently so the class ratio is
preserved in every iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.leaf_clustering import (
    cluster_leaf_vectors,
    extract_leaf_vectors,
)


@dataclass
class StabilityResult:
    """Bootstrap-stability output.

    Attributes
    ----------
    n_iterations : int
        Number of bootstrap iterations executed.
    mean_agreement : float
        Average pairwise agreement rate.
    rating : str
        ``"HIGH"`` (>0.80), ``"MODERATE"`` (>0.60), or ``"LOW"``.
    per_cluster_agreement : dict of int to float
        Agreement rate broken out by reference cluster id.
    """

    n_iterations: int
    mean_agreement: float
    rating: str
    per_cluster_agreement: Dict[int, float]


def run_stability_test(
    df: DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    pred_col: str,
    model_type: str,
    error_metric: str,
    n_iterations: int = 5,
    sample_fraction: float = 0.7,
    n_clusters: int = 5,
    n_trees: int = 100,
    max_depth: int = 8,
    clustering_method: str = "kmeans",
    seed: int = 42,
    stratify_col: Optional[str] = None,
    uid_col: Optional[str] = None,
) -> StabilityResult:
    """Run bootstrap pairwise-agreement stability.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        Source DataFrame with features, label, prediction.
    feature_cols : sequence of str
        Feature columns.
    label_col, pred_col : str
        Ground-truth and prediction column names.
    model_type : str
        Either ``"regression"`` or ``"classification"``.
    error_metric : str
        Metric from :mod:`error_shap_validator.error_targets`.
    n_iterations : int, default 5
        Bootstrap iteration count.
    sample_fraction : float, default 0.7
        Subsample fraction per iteration (per stratum if ``stratify_col``
        is set).
    n_clusters : int, default 5
        Cluster count for each refit.
    n_trees, max_depth : int
        RF hyperparameters.
    clustering_method : str, default "kmeans"
        Clustering algorithm; ``"kmeans"`` or ``"bisecting"``.
    seed : int, default 42
        Random seed; offset by iteration index.
    stratify_col : str, optional
        When given, sample positive/negative classes independently to
        preserve the class ratio in every iteration — essential for
        fraud-imbalanced datasets.
    uid_col : str, optional
        Optional row identifier used to align bootstrap iterations. If
        absent we attach a deterministic monotonically-increasing id.

    Returns
    -------
    StabilityResult
        Overall and per-cluster agreement rates plus a HIGH/MODERATE/LOW
        rating.
    """
    if uid_col is None:
        uid_col = "_stability_uid"
        df = df.withColumn(uid_col, F.monotonically_increasing_id())

    assignments_per_iter: List[Dict[int, int]] = []

    for it in range(n_iterations):
        sampled = _stratified_sample(df, sample_fraction, stratify_col, seed + it)
        with_target = compute_error_target(
            sampled, label_col, pred_col, model_type, error_metric
        )
        rf_result = train_error_rf(
            with_target,
            list(feature_cols),
            model_type,
            error_metric,
            n_trees=n_trees,
            max_depth=max_depth,
            seed=seed + it,
        )
        with_leaves = extract_leaf_vectors(
            rf_result.enriched_df, list(feature_cols), rf_result.model
        )
        clustered, _ = cluster_leaf_vectors(
            with_leaves,
            "_leaf_vector",
            n_clusters,
            clustering_method,
            seed + it,
        )
        assignments = {
            int(r[uid_col]): int(r["_error_cluster"])
            for r in clustered.select(uid_col, "_error_cluster").collect()
        }
        assignments_per_iter.append(assignments)

    overall, per_cluster = _pairwise_agreement(assignments_per_iter)
    if overall > 0.80:
        rating = "HIGH"
    elif overall > 0.60:
        rating = "MODERATE"
    else:
        rating = "LOW"

    return StabilityResult(
        n_iterations=n_iterations,
        mean_agreement=overall,
        rating=rating,
        per_cluster_agreement=per_cluster,
    )


def _stratified_sample(
    df: DataFrame,
    fraction: float,
    stratify_col: Optional[str],
    seed: int,
) -> DataFrame:
    """Stratified or simple subsample for one bootstrap iteration."""
    if stratify_col is None:
        return df.sample(withReplacement=False, fraction=fraction, seed=seed)
    distinct_values = [r[0] for r in df.select(stratify_col).distinct().collect()]
    fractions = {v: fraction for v in distinct_values}
    return df.sampleBy(stratify_col, fractions=fractions, seed=seed)


def _pairwise_agreement(
    assignments_per_iter: List[Dict[int, int]],
) -> Tuple[float, Dict[int, float]]:
    """Compute overall and per-cluster pairwise agreement across iterations."""
    if len(assignments_per_iter) < 2:
        return 1.0, {}

    base = assignments_per_iter[0]
    cluster_counts: Dict[int, int] = {}
    cluster_agree: Dict[int, int] = {}
    total = 0
    agree = 0
    for other in assignments_per_iter[1:]:
        for uid, base_cid in base.items():
            if uid not in other:
                continue
            other_cid = other[uid]
            total += 1
            cluster_counts[base_cid] = cluster_counts.get(base_cid, 0) + 1
            if base_cid == other_cid:
                agree += 1
                cluster_agree[base_cid] = cluster_agree.get(base_cid, 0) + 1

    overall = (agree / total) if total else 1.0
    per_cluster = {
        cid: (cluster_agree.get(cid, 0) / cluster_counts[cid])
        for cid in cluster_counts
        if cluster_counts[cid] > 0
    }
    return overall, per_cluster
