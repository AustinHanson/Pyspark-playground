"""Train the secondary error-predicting Random Forest.

The error RF learns the structure of the primary model's mistakes. Whatever
splits it discovers tell us where in feature space the primary model goes
wrong; the leaf assignments give us a clustering proxy for "wrong for the
same reasons".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Union

from pyspark.ml.classification import (
    RandomForestClassificationModel,
    RandomForestClassifier,
)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressionModel, RandomForestRegressor
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from error_shap_validator.error_targets import is_classification_misclassification

ErrorRFModel = Union[RandomForestRegressionModel, RandomForestClassificationModel]


@dataclass
class ErrorRFResult:
    """Container holding everything produced by :func:`train_error_rf`.

    Attributes
    ----------
    model : RandomForestRegressionModel or RandomForestClassificationModel
        The fitted Spark MLlib RF.
    feature_cols : list of str
        Ordered feature column names supplied by the caller.
    feature_importances : list of (str, float)
        Feature importances sorted descending.
    is_classifier : bool
        True if a classifier was fit (misclassification metric only).
    enriched_df : pyspark.sql.DataFrame
        DataFrame with ``_error_features`` (Vector) and ``_error_pred``
        columns attached for downstream stages.
    """

    model: ErrorRFModel
    feature_cols: List[str]
    feature_importances: List[Tuple[str, float]]
    is_classifier: bool
    enriched_df: DataFrame


def _extract_positive_probability(
    df: DataFrame, prob_col: str, out_col: str
) -> DataFrame:
    """Pull ``P(class=1)`` out of a Spark probability vector column.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame containing a probability vector column.
    prob_col : str
        Name of the probability vector column.
    out_col : str
        Name for the output scalar column.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame with ``out_col`` populated.
    """

    @F.udf(returnType=DoubleType())
    def _to_double(v):
        if v is None:
            return None
        try:
            return float(v[1])
        except (IndexError, TypeError):
            return float(v[0])

    return df.withColumn(out_col, _to_double(F.col(prob_col)))


def train_error_rf(
    df: DataFrame,
    feature_cols: List[str],
    model_type: str,
    error_metric: str,
    n_trees: int = 200,
    max_depth: int = 8,
    subsampling_rate: float = 0.8,
    feature_subset_strategy: str = "sqrt",
    seed: int = 42,
) -> ErrorRFResult:
    """Train an error-predicting RF and attach predictions to ``df``.

    For the ``misclassification`` error metric a
    :class:`RandomForestClassifier` is used and the error prediction is
    ``P(error=1)`` extracted from the probability vector. For all other
    metrics a :class:`RandomForestRegressor` is fit on the continuous error
    target.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame already enriched by
        :func:`~error_shap_validator.error_targets.compute_error_target`.
    feature_cols : list of str
        Same feature columns the primary model consumed.
    model_type : str
        Either ``"regression"`` or ``"classification"``.
    error_metric : str
        One of the metrics from :mod:`error_shap_validator.error_targets`.
    n_trees : int, default 200
        Number of RF trees.
    max_depth : int, default 8
        Per-tree maximum depth.
    subsampling_rate : float, default 0.8
        Row-level bagging rate.
    feature_subset_strategy : str, default "sqrt"
        Spark's ``featureSubsetStrategy``.
    seed : int, default 42
        Random seed.

    Returns
    -------
    ErrorRFResult
        Contains the fitted model, feature ordering, sorted importances,
        and the DataFrame with ``_error_features`` and ``_error_pred``.
    """
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="_error_features")
    assembled = assembler.transform(df)

    is_classifier = is_classification_misclassification(model_type, error_metric)

    if is_classifier:
        rf = RandomForestClassifier(
            featuresCol="_error_features",
            labelCol="_error_target",
            numTrees=n_trees,
            maxDepth=max_depth,
            subsamplingRate=subsampling_rate,
            featureSubsetStrategy=feature_subset_strategy,
            seed=seed,
            probabilityCol="_error_prob_vec",
            predictionCol="_error_hard_pred",
            rawPredictionCol="_error_raw",
        )
        model = rf.fit(assembled)
        scored = model.transform(assembled)
        scored = _extract_positive_probability(scored, "_error_prob_vec", "_error_pred")
    else:
        rf = RandomForestRegressor(
            featuresCol="_error_features",
            labelCol="_error_target",
            numTrees=n_trees,
            maxDepth=max_depth,
            subsamplingRate=subsampling_rate,
            featureSubsetStrategy=feature_subset_strategy,
            seed=seed,
            predictionCol="_error_pred",
        )
        model = rf.fit(assembled)
        scored = model.transform(assembled)

    importances = list(model.featureImportances.toArray())
    paired = sorted(
        zip(feature_cols, [float(x) for x in importances]),
        key=lambda kv: kv[1],
        reverse=True,
    )

    return ErrorRFResult(
        model=model,
        feature_cols=list(feature_cols),
        feature_importances=paired,
        is_classifier=is_classifier,
        enriched_df=scored,
    )
