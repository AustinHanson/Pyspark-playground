"""Cluster profiling, feature diagnostics, and cross-cluster similarity."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from error_shap_validator.models import ClusterProfile, FeatureDiagnostic
from error_shap_validator.shap_aggregation import ClusterSHAPStats


def build_cluster_profiles(
    df: DataFrame,
    label_col: str,
    pred_col: str,
    model_type: str,
    classification_threshold: float = 0.5,
    cluster_col: str = "_error_cluster",
    error_col: str = "_error_target",
    residual_col: str = "_signed_residual",
) -> List[ClusterProfile]:
    """Compute per-cluster profile rows.

    The aggregation runs entirely in Spark; only the final small
    per-cluster row set is collected.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame with cluster ids attached.
    label_col : str
        Ground-truth column name.
    pred_col : str
        Primary-model prediction column.
    model_type : str
        Either ``"regression"`` or ``"classification"``.
    classification_threshold : float, default 0.5
        Threshold for converting probabilities to hard labels.
    cluster_col : str, default "_error_cluster"
        Cluster id column.
    error_col : str, default "_error_target"
        Error target column produced by ``compute_error_target``.
    residual_col : str, default "_signed_residual"
        Signed residual column.

    Returns
    -------
    list of ClusterProfile
        Profile per cluster, sorted by ``cluster_id`` ascending.
    """
    is_classification = model_type == "classification"

    label = F.col(label_col).cast(DoubleType())
    pred = F.col(pred_col).cast(DoubleType())
    err = F.col(error_col)
    resid = F.col(residual_col)
    cl = F.col(cluster_col)

    aggs = [
        F.count(F.lit(1)).alias("n_obs"),
        F.mean(err).alias("mean_error"),
        F.expr(f"percentile_approx({error_col}, 0.5)").alias("median_error"),
        F.expr(f"percentile_approx({error_col}, 0.95)").alias("p95_error"),
        F.stddev(err).alias("std_error"),
        F.mean(label).alias("mean_actual"),
        F.mean(pred).alias("mean_predicted"),
        F.mean(resid).alias("bias"),
    ]

    if is_classification:
        hard = F.when(pred >= classification_threshold, 1.0).otherwise(0.0)
        aggs.extend(
            [
                F.sum(F.when(label == 1.0, 1.0).otherwise(0.0)).alias("positive_count"),
                F.mean(F.when(label == 1.0, 1.0).otherwise(0.0)).alias("positive_rate"),
                F.sum(F.when((hard == 1.0) & (label == 1.0), 1.0).otherwise(0.0)).alias(
                    "tp"
                ),
                F.sum(F.when((hard == 1.0) & (label == 0.0), 1.0).otherwise(0.0)).alias(
                    "fp"
                ),
                F.sum(F.when((hard == 0.0) & (label == 1.0), 1.0).otherwise(0.0)).alias(
                    "fn"
                ),
                F.sum(F.when((hard == 0.0) & (label == 0.0), 1.0).otherwise(0.0)).alias(
                    "tn"
                ),
            ]
        )

    rows = df.groupBy(cl).agg(*aggs).collect()

    total = sum(int(r["n_obs"]) for r in rows)
    total_fn = sum(int(r["fn"]) for r in rows) if is_classification else 0

    profiles: List[ClusterProfile] = []
    for r in rows:
        cid = int(r[cluster_col])
        n = int(r["n_obs"])
        pct = (n / total * 100.0) if total else 0.0
        prof = ClusterProfile(
            cluster_id=cid,
            n_obs=n,
            pct_of_portfolio=pct,
            mean_error=float(r["mean_error"] or 0.0),
            median_error=float(r["median_error"] or 0.0),
            p95_error=float(r["p95_error"] or 0.0),
            std_error=float(r["std_error"] or 0.0),
            mean_actual=float(r["mean_actual"] or 0.0),
            mean_predicted=float(r["mean_predicted"] or 0.0),
            bias=float(r["bias"] or 0.0),
        )
        if is_classification:
            tp = int(r["tp"] or 0)
            fp = int(r["fp"] or 0)
            fn = int(r["fn"] or 0)
            tn = int(r["tn"] or 0)
            prof.positive_class_count = int(r["positive_count"] or 0)
            prof.positive_class_rate = float(r["positive_rate"] or 0.0)
            prof.true_positives = tp
            prof.false_positives = fp
            prof.false_negatives = fn
            prof.true_negatives = tn
            prof.accuracy = (tp + tn) / n if n else 0.0
            prof.precision = tp / (tp + fp) if (tp + fp) else 0.0
            prof.recall = tp / (tp + fn) if (tp + fn) else 0.0
            prof.fn_rate_vs_portfolio = (fn / total_fn * 100.0) if total_fn else 0.0
        profiles.append(prof)

    profiles.sort(key=lambda p: p.cluster_id)
    return profiles


def build_feature_diagnostics(
    cluster_stats: List[ClusterSHAPStats],
    error_rf_importances: Dict[str, float],
    primary_reliance: Optional[Dict[str, float]] = None,
    feature_cols: Optional[Sequence[str]] = None,
) -> Dict[int, List[FeatureDiagnostic]]:
    """Assemble per-cluster :class:`FeatureDiagnostic` lists.

    Parameters
    ----------
    cluster_stats : list of ClusterSHAPStats
        Output of :func:`shap_aggregation.aggregate_cluster_shap`.
    error_rf_importances : dict of str to float
        Feature importances from the trained error RF.
    primary_reliance : dict of str to float, optional
        Normalised proxy in ``[0, 1]`` for the primary model's use of each
        feature. If absent we fall back to global mean ``|SHAP|`` across
        all clusters.
    feature_cols : sequence of str, optional
        Output ordering. If absent the order is non-deterministic.

    Returns
    -------
    dict of int to list of FeatureDiagnostic
        Diagnostics grouped by cluster id.
    """
    by_cluster: Dict[int, List[ClusterSHAPStats]] = {}
    for s in cluster_stats:
        by_cluster.setdefault(s.cluster_id, []).append(s)

    if primary_reliance is None:
        primary_reliance = _approximate_primary_reliance(cluster_stats)

    erf_norm = _normalise_dict(error_rf_importances)
    pri_norm = _normalise_dict(primary_reliance)

    out: Dict[int, List[FeatureDiagnostic]] = {}
    for cid, items in by_cluster.items():
        abs_vals = sorted(s.mean_abs_shap for s in items)
        div_vals = sorted(s.class_divergence for s in items)
        p75_abs = _percentile(abs_vals, 0.75)
        p80_div = _percentile(div_vals, 0.80)

        diagnostics: List[FeatureDiagnostic] = []
        for s in items:
            erf_imp = float(erf_norm.get(s.feature, 0.0))
            pri = float(pri_norm.get(s.feature, 0.0))
            mismatch = erf_imp - pri
            direction = (
                "positive"
                if s.pct_positive > 0.7
                else "negative" if s.pct_positive < 0.3 else "mixed"
            )
            problematic = (
                (erf_imp > 0.05 and abs(s.bias_contribution) > 0.3)
                or (mismatch > 0.1)
                or (s.mean_abs_shap > p75_abs and abs(s.bias_contribution) > 0.2)
                or (s.class_divergence > p80_div and p80_div > 0.0)
            )
            diagnosis_parts: List[str] = []
            if mismatch > 0.1:
                diagnosis_parts.append(
                    "error model uses this feature more than the primary model"
                    " — likely under-weighted"
                )
            if abs(s.bias_contribution) > 0.3 and erf_imp > 0.05:
                sign = "positive" if s.bias_contribution > 0 else "negative"
                diagnosis_parts.append(
                    f"feature contributes a {sign} bias inside this cluster"
                )
            if s.class_divergence > p80_div and p80_div > 0.0:
                diagnosis_parts.append(
                    "feature behaves differently for actual-positive vs "
                    "actual-negative observations"
                )
            if not diagnosis_parts and problematic:
                diagnosis_parts.append("flagged via composite threshold")
            diagnostics.append(
                FeatureDiagnostic(
                    feature_name=s.feature,
                    mean_shap=s.mean_shap,
                    std_shap=s.std_shap,
                    mean_abs_shap=s.mean_abs_shap,
                    shap_direction=direction,
                    error_rf_importance=erf_imp,
                    primary_model_reliance=pri,
                    mismatch_score=mismatch,
                    bias_contribution=s.bias_contribution,
                    is_problematic=problematic,
                    diagnosis="; ".join(diagnosis_parts),
                    shap_mean_positive_class=(
                        0.0 if math.isnan(s.shap_pos_class) else s.shap_pos_class
                    ),
                    shap_mean_negative_class=(
                        0.0 if math.isnan(s.shap_neg_class) else s.shap_neg_class
                    ),
                    class_shap_divergence=s.class_divergence,
                )
            )
        if feature_cols is not None:
            order = {f: i for i, f in enumerate(feature_cols)}
            diagnostics.sort(key=lambda d: order.get(d.feature_name, 1_000_000))
        out[cid] = diagnostics
    return out


def _approximate_primary_reliance(
    stats: List[ClusterSHAPStats],
) -> Dict[str, float]:
    """Fallback primary reliance proxy: global mean ``|SHAP|`` per feature."""
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for s in stats:
        totals[s.feature] = totals.get(s.feature, 0.0) + s.mean_abs_shap
        counts[s.feature] = counts.get(s.feature, 0) + 1
    return {f: (totals[f] / counts[f]) for f in totals}


def _normalise_dict(d: Dict[str, float]) -> Dict[str, float]:
    """Return ``d`` rescaled so that the sum of absolute values is 1."""
    total = sum(abs(v) for v in d.values())
    if total <= 1e-12:
        return {k: 0.0 for k in d}
    return {k: float(abs(v) / total) for k, v in d.items()}


def _percentile(sorted_vals: List[float], q: float) -> float:
    """Return the ``q``-percentile of an already-sorted list."""
    if not sorted_vals:
        return 0.0
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def cross_cluster_similarity(
    diagnostics: Dict[int, List[FeatureDiagnostic]],
    threshold: float = 0.7,
) -> Dict[int, List[int]]:
    """Compute cosine similarity between mean-SHAP vectors of each cluster.

    Parameters
    ----------
    diagnostics : dict of int to list of FeatureDiagnostic
        Output of :func:`build_feature_diagnostics`.
    threshold : float, default 0.7
        Minimum cosine similarity to consider two clusters related.

    Returns
    -------
    dict of int to list of int
        ``cluster_id -> [related_cluster_ids]``. Symmetric by construction.
    """
    cluster_ids = sorted(diagnostics.keys())
    if not cluster_ids:
        return {}
    feature_names = [d.feature_name for d in diagnostics[cluster_ids[0]]]
    vectors = {
        cid: [
            next(
                (d.mean_shap for d in diagnostics[cid] if d.feature_name == f),
                0.0,
            )
            for f in feature_names
        ]
        for cid in cluster_ids
    }

    out: Dict[int, List[int]] = {cid: [] for cid in cluster_ids}
    for i, a in enumerate(cluster_ids):
        for b in cluster_ids[i + 1 :]:
            sim = _cosine(vectors[a], vectors[b])
            if sim >= threshold:
                out[a].append(b)
                out[b].append(a)
    return out


def _cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return num / (da * db)
