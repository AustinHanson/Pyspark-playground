"""Per-cluster SHAP statistics computed entirely in Spark.

Once :py:mod:`error_shap_validator.shap_strategy` has attached a
``_shap_values`` array column, we explode that array into per-feature
scalar columns and run all aggregation through ``groupBy``. This is what
makes the framework fraud-safe: every minority-class observation is
preserved in the cluster's SHAP profile because the aggregation is exact,
not subsampled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from error_shap_validator.shap_strategy import SHAP_VALUES_COL


@dataclass
class ClusterSHAPStats:
    """SHAP statistics for one ``(cluster, feature)`` pair.

    Attributes
    ----------
    cluster_id : int
        Cluster identifier.
    feature : str
        Feature name.
    mean_shap, std_shap, mean_abs_shap : float
        Distribution statistics across the cluster.
    pct_positive : float
        Share of observations whose SHAP value is positive.
    shap_residual_cov : float
        Centred covariance between SHAP value and signed residual.
    shap_pos_class, shap_neg_class : float
        Mean SHAP conditioned on actual class (NaN if a class is absent).
    class_divergence : float
        ``|shap_pos_class - shap_neg_class|`` (zero when undefined).
    bias_contribution : float
        Pearson correlation between SHAP and signed residual, clamped to
        ``[-1, 1]``.
    """

    cluster_id: int
    feature: str
    mean_shap: float
    std_shap: float
    mean_abs_shap: float
    pct_positive: float
    shap_residual_cov: float
    shap_pos_class: float
    shap_neg_class: float
    class_divergence: float
    bias_contribution: float


def explode_shap_columns(
    df: DataFrame, feature_cols: Sequence[str], shap_col: str = SHAP_VALUES_COL
) -> DataFrame:
    """Add ``_shap_<feature>`` columns by indexing into the SHAP array.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame with a SHAP array column.
    feature_cols : sequence of str
        Features in the order used when SHAP values were computed.
    shap_col : str, default :data:`SHAP_VALUES_COL`
        Name of the array column to explode.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame with one ``_shap_<feature>`` column per feature.
    """
    out = df
    for i, feat in enumerate(feature_cols):
        out = out.withColumn(
            _shap_col_name(feat),
            F.col(shap_col).getItem(i).cast(DoubleType()),
        )
    return out


def _shap_col_name(feature: str) -> str:
    """Return the conventional name of the per-feature SHAP scalar column."""
    return f"_shap_{feature}"


def aggregate_cluster_shap(
    df: DataFrame,
    feature_cols: Sequence[str],
    cluster_col: str = "_error_cluster",
    label_col: str = "label",
    residual_col: str = "_signed_residual",
) -> Tuple[DataFrame, List[ClusterSHAPStats]]:
    """Compute the full per-cluster, per-feature SHAP statistics table.

    The DataFrame must already have ``_shap_<feature>`` columns attached
    (i.e. :func:`explode_shap_columns` has been called).

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame with exploded SHAP scalar columns.
    feature_cols : sequence of str
        Feature names matching the exploded columns.
    cluster_col : str, default "_error_cluster"
        Cluster id column.
    label_col : str, default "label"
        Ground-truth label column. Used for class-conditional aggregations.
    residual_col : str, default "_signed_residual"
        Signed-residual column from
        :func:`~error_shap_validator.error_targets.compute_error_target`.

    Returns
    -------
    tuple
        ``(aggregated_spark_df, stats_list)``. The Spark DataFrame has one
        row per cluster with columns named ``mean_shap__<feat>``,
        ``std_shap__<feat>``, etc. The stats list is a flat sequence of
        :class:`ClusterSHAPStats` for downstream consumers that prefer
        Python objects.
    """
    aggs: List = []
    for feat in feature_cols:
        s = F.col(_shap_col_name(feat))
        aggs.extend(
            [
                F.mean(s).alias(f"mean_shap__{feat}"),
                F.stddev(s).alias(f"std_shap__{feat}"),
                F.mean(F.abs(s)).alias(f"mean_abs_shap__{feat}"),
                F.mean(F.when(s > 0, 1.0).otherwise(0.0)).alias(f"pct_pos__{feat}"),
                F.mean(s * F.col(residual_col)).alias(f"cov_resid__{feat}"),
                F.mean(F.when(F.col(label_col) == 1, s)).alias(f"shap_pos__{feat}"),
                F.mean(F.when(F.col(label_col) == 0, s)).alias(f"shap_neg__{feat}"),
            ]
        )
    aggs.append(F.stddev(F.col(residual_col)).alias("std_residual"))
    aggs.append(F.mean(F.col(residual_col)).alias("mean_residual"))

    cluster_stats_df = df.groupBy(cluster_col).agg(*aggs)
    rows = cluster_stats_df.collect()

    out: List[ClusterSHAPStats] = []
    for row in rows:
        cid = int(row[cluster_col])
        std_resid = float(row["std_residual"] or 0.0)
        mean_resid = float(row["mean_residual"] or 0.0)
        for feat in feature_cols:
            mean_shap = float(row[f"mean_shap__{feat}"] or 0.0)
            std_shap = float(row[f"std_shap__{feat}"] or 0.0)
            mean_abs = float(row[f"mean_abs_shap__{feat}"] or 0.0)
            pct_pos = float(row[f"pct_pos__{feat}"] or 0.0)
            cov = float(row[f"cov_resid__{feat}"] or 0.0)
            shap_pos = row[f"shap_pos__{feat}"]
            shap_neg = row[f"shap_neg__{feat}"]
            shap_pos_f = float(shap_pos) if shap_pos is not None else float("nan")
            shap_neg_f = float(shap_neg) if shap_neg is not None else float("nan")
            divergence = (
                abs(shap_pos_f - shap_neg_f)
                if not (_is_nan(shap_pos_f) or _is_nan(shap_neg_f))
                else 0.0
            )
            adjusted_cov = cov - mean_shap * mean_resid
            denom = std_shap * std_resid
            corr = adjusted_cov / denom if denom > 1e-12 else 0.0
            corr = max(-1.0, min(1.0, corr))
            out.append(
                ClusterSHAPStats(
                    cluster_id=cid,
                    feature=feat,
                    mean_shap=mean_shap,
                    std_shap=std_shap,
                    mean_abs_shap=mean_abs,
                    pct_positive=pct_pos,
                    shap_residual_cov=adjusted_cov,
                    shap_pos_class=shap_pos_f,
                    shap_neg_class=shap_neg_f,
                    class_divergence=divergence,
                    bias_contribution=corr,
                )
            )
    return cluster_stats_df, out


def _is_nan(x: float) -> bool:
    """Return True when ``x`` is NaN."""
    return x != x
