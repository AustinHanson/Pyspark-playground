"""Leaf-vector extraction and clustering.

We deliberately avoid building a proximity matrix (O(n^2) cost) and instead
project each observation onto the per-tree predicted-leaf-value vector. Two
observations that traversed the same path in the same tree end up in the same
leaf and contribute the same value at that index; their cosine/Euclidean
similarity is therefore a faithful proxy for proximity.

The proxy is strongest for regression error targets (each tree leaf can take
any real value) and weakest for the binary misclassification classifier
(only two distinct leaf predictions per tree). When the target is binary the
caller should consider switching to ``probability_error`` before clustering.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import array_to_vector
from pyspark.ml.linalg import Vectors
from pyspark.ml.regression import RandomForestRegressionModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType

ErrorRFModel = Union[RandomForestRegressionModel, RandomForestClassificationModel]


def _broadcast_trees(spark: SparkSession, model: ErrorRFModel):
    """Broadcast each tree's prediction transform.

    We can't pickle the JVM-backed tree object inside a pandas_udf, so we use
    Spark's own ``model.trees`` list and rely on Spark's broadcast of the
    parent model. The pandas_udf below references the broadcast variable by
    closure.
    """
    trees = model.trees
    return spark.sparkContext.broadcast(trees), len(trees)


def extract_leaf_vectors(
    df: DataFrame,
    feature_cols: List[str],
    model: ErrorRFModel,
    out_col: str = "_leaf_vector",
) -> DataFrame:
    """Attach a per-tree leaf-prediction vector to every observation.

    Implementation note: Spark MLlib does not (in 3.x) expose a public
    ``predictLeaf`` for the Python API on every tree. We approximate the leaf
    proxy by capturing the per-tree predicted value for each row. Trees of
    bounded depth produce a small set of distinct leaf values, so equal values
    at the same index = same leaf with very high probability — exactly what
    the proxy needs.

    Args:
        df: DataFrame with ``_error_features`` Vector column already attached.
        feature_cols: Ordered feature names.
        model: Trained error RF.
        out_col: Output column name (vector of length ``n_trees``).

    Returns:
        DataFrame with ``out_col`` (ML Vector) and ``out_col + "_array"``
        (ArrayType[Double]) for downstream consumption.
    """
    if "_error_features" not in df.columns:
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="_error_features")
        df = assembler.transform(df)

    trees = model.trees
    n_trees = len(trees)

    # Each tree.transform expects a DataFrame with _error_features. We compute
    # tree predictions as separate columns then assemble them into an array.
    tree_pred_cols: List[str] = []
    cur = df
    for i, tree in enumerate(trees):
        col_name = f"_tree_pred_{i}"
        prob_col = f"_tree_prob_{i}"
        raw_col = f"_tree_raw_{i}"
        # Each tree is itself a transformer; we override every output column
        # so that successive transforms (and existing columns from the parent
        # classifier such as _error_prob_vec) don't collide.
        tree.setPredictionCol(col_name)
        if hasattr(tree, "setProbabilityCol"):
            tree.setProbabilityCol(prob_col)
        if hasattr(tree, "setRawPredictionCol"):
            tree.setRawPredictionCol(raw_col)
        cur = tree.transform(cur)
        for aux in (prob_col, raw_col, "rawPrediction", "probability"):
            if aux in cur.columns and aux != col_name:
                cur = cur.drop(aux)
        tree_pred_cols.append(col_name)

    array_expr = F.array(*[F.col(c).cast(DoubleType()) for c in tree_pred_cols])
    cur = cur.withColumn(out_col + "_array", array_expr)
    cur = cur.withColumn(out_col, array_to_vector(F.col(out_col + "_array")))

    # Don't leak the per-tree scalar columns into downstream stages.
    cur = cur.drop(*tree_pred_cols)
    return cur


def cluster_leaf_vectors(
    df: DataFrame,
    leaf_vec_col: str,
    n_clusters: int,
    method: str = "kmeans",
    seed: int = 42,
    out_col: str = "_error_cluster",
    max_iter: int = 30,
) -> Tuple[DataFrame, object]:
    """KMeans / BisectingKMeans on the leaf-vector representation.

    Returns:
        (DataFrame with ``out_col``, fitted clustering model)
    """
    if method == "kmeans":
        clusterer = KMeans(
            featuresCol=leaf_vec_col,
            predictionCol=out_col,
            k=n_clusters,
            seed=seed,
            maxIter=max_iter,
        )
    elif method == "bisecting":
        clusterer = BisectingKMeans(
            featuresCol=leaf_vec_col,
            predictionCol=out_col,
            k=n_clusters,
            seed=seed,
            maxIter=max_iter,
        )
    else:
        raise ValueError(f"Unknown clustering method: {method!r}")

    model = clusterer.fit(df)
    clustered = model.transform(df)
    return clustered, model
