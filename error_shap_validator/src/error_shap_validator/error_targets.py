"""Error target construction.

The error target is the dependent variable for the secondary
error-predicting Random Forest. Choosing it correctly is what makes the
rest of the pipeline meaningful: a poorly chosen target either washes out
the signal or focuses on the wrong kind of mistake.

Notes
-----
Two columns are added to the DataFrame:

``_error_target``
    Non-negative scalar that the error RF feeds on. Higher values indicate
    a worse primary-model prediction.
``_signed_residual``
    ``predicted - actual``. Used downstream for bias decomposition.
"""

from __future__ import annotations

from typing import Iterable

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

VALID_REGRESSION_METRICS = ("absolute_residual", "squared_residual")
VALID_CLASSIFICATION_METRICS = ("misclassification", "probability_error", "logloss")
LOGLOSS_EPS = 1e-15


def compute_error_target(
    df: DataFrame,
    label_col: str,
    pred_col: str,
    model_type: str,
    error_metric: str,
    classification_threshold: float = 0.5,
    min_error_prevalence: float = 0.005,
) -> DataFrame:
    """Add ``_error_target`` and ``_signed_residual`` columns to ``df``.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        Spark DataFrame with at least ``label_col`` and ``pred_col``.
    label_col : str
        Ground-truth column name.
    pred_col : str
        Primary model output column name. For classification this should be
        the probability of the positive class, not the hard label.
    model_type : str
        Either ``"regression"`` or ``"classification"``.
    error_metric : str
        One of the metrics listed in :data:`VALID_REGRESSION_METRICS` or
        :data:`VALID_CLASSIFICATION_METRICS`.
    classification_threshold : float, default 0.5
        Decision threshold for converting probabilities into hard labels for
        the ``misclassification`` metric.
    min_error_prevalence : float, default 0.005
        When ``misclassification`` is selected, raise if the resulting error
        rate is below this fraction. With sparser errors the secondary
        classifier degenerates; the caller should prefer
        ``probability_error`` or ``logloss``.

    Returns
    -------
    pyspark.sql.DataFrame
        New DataFrame with ``_error_target`` (non-negative double) and
        ``_signed_residual`` (double, ``pred - actual``).

    Raises
    ------
    ValueError
        For unknown metrics, mismatched ``metric``/``model_type``, or
        misclassification rate below ``min_error_prevalence``.
    """
    if model_type not in ("regression", "classification"):
        raise ValueError(
            f"model_type must be 'regression' or 'classification', got {model_type!r}"
        )

    label = F.col(label_col).cast(DoubleType())
    pred = F.col(pred_col).cast(DoubleType())
    signed = (pred - label).alias("_signed_residual")

    if model_type == "regression":
        if error_metric not in VALID_REGRESSION_METRICS:
            raise ValueError(
                f"error_metric for regression must be one of "
                f"{VALID_REGRESSION_METRICS}, got {error_metric!r}"
            )
        if error_metric == "absolute_residual":
            target = F.abs(label - pred)
        else:
            target = (label - pred) * (label - pred)
        return df.withColumn("_error_target", target.cast(DoubleType())).withColumn(
            "_signed_residual", signed
        )

    if error_metric not in VALID_CLASSIFICATION_METRICS:
        raise ValueError(
            f"error_metric for classification must be one of "
            f"{VALID_CLASSIFICATION_METRICS}, got {error_metric!r}"
        )

    if error_metric == "misclassification":
        hard = F.when(pred >= classification_threshold, 1.0).otherwise(0.0)
        target = F.when(hard != label, 1.0).otherwise(0.0)
        out = df.withColumn("_error_target", target.cast(DoubleType())).withColumn(
            "_signed_residual", signed
        )
        rate_row = out.agg(F.mean("_error_target").alias("rate")).collect()[0]
        rate = float(rate_row["rate"] or 0.0)
        if rate < min_error_prevalence:
            raise ValueError(
                f"Misclassification rate {rate:.4%} is below the minimum "
                f"prevalence {min_error_prevalence:.2%}. Use 'probability_error' "
                f"or 'logloss' so the error RF has continuous signal to learn."
            )
        return out

    if error_metric == "probability_error":
        target = F.abs(pred - label)
    else:
        clipped = F.when(pred < LOGLOSS_EPS, F.lit(LOGLOSS_EPS)).otherwise(
            F.when(pred > 1.0 - LOGLOSS_EPS, F.lit(1.0 - LOGLOSS_EPS)).otherwise(pred)
        )
        target = -(label * F.log(clipped) + (1.0 - label) * F.log(1.0 - clipped))

    return df.withColumn("_error_target", target.cast(DoubleType())).withColumn(
        "_signed_residual", signed
    )


def is_classification_misclassification(model_type: str, error_metric: str) -> bool:
    """Return True when the error target is a 0/1 misclassification flag.

    Parameters
    ----------
    model_type : str
        Either ``"regression"`` or ``"classification"``.
    error_metric : str
        One of the supported error metric names.

    Returns
    -------
    bool
        True when the configuration produces a binary error target.
    """
    return model_type == "classification" and error_metric == "misclassification"


def describe_metrics() -> Iterable[str]:
    """Return human-readable descriptions of the supported error metrics.

    Returns
    -------
    Iterable[str]
        One short sentence per supported metric.
    """
    return (
        "absolute_residual (regression): |label - pred|",
        "squared_residual (regression): (label - pred)^2",
        "misclassification (classification): 0/1 indicator vs threshold",
        "probability_error (classification): |pred - label|, continuous",
        "logloss (classification): -[y log p + (1-y) log(1-p)] with eps clipping",
    )
