"""Temporal drift analysis across error clusters.

Given a dataset already enriched with ``_error_cluster`` and a time bucket
column, this module produces three views:

    * cluster size / mean error / bias by time bucket;
    * early-third vs late-third population migration per cluster;
    * a textual drift label: ``GROWING``, ``SHRINKING``, ``STABLE``.

A "third" here is the chronological partition: rows are ordered by the time
column and split into three equal contiguous buckets, regardless of calendar
spacing. This is robust to gaps and leaves the caller free to use any time
representation (ints, dates, strings).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


@dataclass
class TemporalSlice:
    cluster_id: int
    bucket: str
    n_obs: int
    mean_error: float
    bias: float


@dataclass
class TemporalDrift:
    cluster_id: int
    early_share: float
    late_share: float
    drift_label: str  # GROWING / SHRINKING / STABLE


def temporal_breakdown(
    df: DataFrame,
    time_col: str,
    cluster_col: str = "_error_cluster",
    error_col: str = "_error_target",
    residual_col: str = "_signed_residual",
) -> List[TemporalSlice]:
    rows = (
        df.groupBy(time_col, cluster_col)
        .agg(
            F.count(F.lit(1)).alias("n_obs"),
            F.mean(error_col).alias("mean_error"),
            F.mean(residual_col).alias("bias"),
        )
        .collect()
    )
    return [
        TemporalSlice(
            cluster_id=int(r[cluster_col]),
            bucket=str(r[time_col]),
            n_obs=int(r["n_obs"]),
            mean_error=float(r["mean_error"] or 0.0),
            bias=float(r["bias"] or 0.0),
        )
        for r in rows
    ]


def temporal_drift(
    df: DataFrame,
    time_col: str,
    cluster_col: str = "_error_cluster",
    growing_threshold: float = 0.20,
) -> List[TemporalDrift]:
    """Compute early-third vs late-third population shares per cluster.

    A cluster is GROWING if its share of the population increases by more
    than ``growing_threshold`` between thirds, SHRINKING if it decreases by
    that much, STABLE otherwise.
    """
    indexed = df.withColumn(
        "_time_rank",
        F.row_number().over(Window.orderBy(F.col(time_col))),
    )
    total = indexed.count()
    if total < 3:
        return []
    third = max(total // 3, 1)
    early_cut = third
    late_cut = total - third

    early = indexed.filter(F.col("_time_rank") <= early_cut)
    late = indexed.filter(F.col("_time_rank") > late_cut)
    early_n = early.count() or 1
    late_n = late.count() or 1

    early_counts = {
        int(r[cluster_col]): int(r["c"])
        for r in early.groupBy(cluster_col).agg(F.count(F.lit(1)).alias("c")).collect()
    }
    late_counts = {
        int(r[cluster_col]): int(r["c"])
        for r in late.groupBy(cluster_col).agg(F.count(F.lit(1)).alias("c")).collect()
    }
    cluster_ids = sorted(set(early_counts) | set(late_counts))
    out: List[TemporalDrift] = []
    for cid in cluster_ids:
        es = early_counts.get(cid, 0) / early_n
        ls = late_counts.get(cid, 0) / late_n
        if es < 1e-9:
            label = "GROWING" if ls > 0 else "STABLE"
        else:
            change = (ls - es) / es
            if change > growing_threshold:
                label = "GROWING"
            elif change < -growing_threshold:
                label = "SHRINKING"
            else:
                label = "STABLE"
        out.append(TemporalDrift(cluster_id=cid, early_share=es, late_share=ls, drift_label=label))
    return out
