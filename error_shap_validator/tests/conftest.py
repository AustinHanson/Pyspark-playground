"""Shared pytest fixtures: a local SparkSession and three synthetic datasets.

Synthetic datasets are deterministic (numpy seed=42). They are intentionally
small so the test suite runs in a few seconds on a laptop, but each contains
the structural feature the corresponding code path needs to exercise.
"""

from __future__ import annotations

import os
import sys
from typing import Iterator, List

import numpy as np
import pytest
from pyspark.sql import DataFrame, SparkSession

# Allow running tests without installing the package.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


@pytest.fixture(scope="session")
def spark() -> Iterator[SparkSession]:
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("error_shap_validator-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    yield spark
    spark.stop()


# ---------------------------------------------------------------- regression
@pytest.fixture(scope="session")
def regression_df(spark: SparkSession) -> DataFrame:
    rng = np.random.default_rng(42)
    n = 1000
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    f4 = rng.normal(0, 1, n)
    f5 = rng.normal(0, 1, n)
    label = 0.5 * f1 + 0.3 * f2 + 0.1 * f3 + rng.normal(0, 0.2, n)
    # Inject error structure: under-prediction when f4 > 1 and over-prediction
    # when f5 < -1. Otherwise the error is near random.
    pred = label.copy()
    pred[f4 > 1.0] -= 0.8 + rng.normal(0, 0.1, np.sum(f4 > 1.0))
    pred[f5 < -1.0] += 0.7 + rng.normal(0, 0.1, np.sum(f5 < -1.0))
    pred += rng.normal(0, 0.2, n)
    rows = list(
        zip(
            f1.tolist(),
            f2.tolist(),
            f3.tolist(),
            f4.tolist(),
            f5.tolist(),
            label.tolist(),
            pred.tolist(),
        )
    )
    return spark.createDataFrame(
        rows,
        ["f1", "f2", "f3", "f4", "f5", "label", "prediction"],
    )


@pytest.fixture
def regression_features() -> List[str]:
    return ["f1", "f2", "f3", "f4", "f5"]


# ---------------------------------------------------------- balanced classifier
@pytest.fixture(scope="session")
def balanced_classification_df(spark: SparkSession) -> DataFrame:
    rng = np.random.default_rng(43)
    n = 1000
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    f4 = rng.normal(0, 1, n)
    f5 = rng.normal(0, 1, n)
    logits = 0.8 * f1 + 0.6 * f2 - 0.4 * f3 + rng.normal(0, 0.5, n)
    p_true = 1.0 / (1.0 + np.exp(-logits))
    label = (rng.uniform(0, 1, n) < p_true).astype(int)
    # Primary model predicts probabilities with localized miscalibration.
    p_pred = p_true + 0.15 * (f4 > 0.8) - 0.15 * (f5 < -0.8)
    p_pred += rng.normal(0, 0.05, n)
    p_pred = np.clip(p_pred, 1e-4, 1 - 1e-4)
    rows = list(
        zip(
            f1.tolist(),
            f2.tolist(),
            f3.tolist(),
            f4.tolist(),
            f5.tolist(),
            label.tolist(),
            p_pred.tolist(),
        )
    )
    return spark.createDataFrame(
        rows,
        ["f1", "f2", "f3", "f4", "f5", "label", "prediction"],
    )


@pytest.fixture
def classification_features() -> List[str]:
    return ["f1", "f2", "f3", "f4", "f5"]


# ---------------------------------------------------------- fraud-imbalanced
@pytest.fixture(scope="session")
def fraud_df(spark: SparkSession) -> DataFrame:
    """0.5% positive rate with concentrated FN injection.

    Roughly 50 fraud cases out of 10000. The error injection guarantees that
    when feature_1 > 0.8 AND feature_3 < -0.2 the model substantially
    under-predicts fraud probability — those rows become concentrated false
    negatives that any sensible severity ranking should surface.
    """
    rng = np.random.default_rng(44)
    n = 10000
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    f4 = rng.normal(0, 1, n)
    f5 = rng.normal(0, 1, n)

    base_logit = -6.0 + 0.7 * f1 + 0.5 * f2 - 0.3 * f3
    # Push the truly-fraudy cluster (f1 high, f3 low) higher.
    fraud_zone = (f1 > 0.8) & (f3 < -0.2)
    base_logit = base_logit + 1.6 * fraud_zone
    p_true = 1.0 / (1.0 + np.exp(-base_logit))
    label = (rng.uniform(0, 1, n) < p_true).astype(int)

    # Primary model predictions: under-predict in the fraud zone (error injection).
    pred = p_true.copy()
    pred[fraud_zone] *= 0.15  # severely under-predicts in fraud zone
    pred += rng.normal(0, 0.005, n)
    pred = np.clip(pred, 1e-4, 1 - 1e-4)

    rows = list(
        zip(
            f1.tolist(),
            f2.tolist(),
            f3.tolist(),
            f4.tolist(),
            f5.tolist(),
            label.tolist(),
            pred.tolist(),
        )
    )
    return spark.createDataFrame(
        rows,
        ["f1", "f2", "f3", "f4", "f5", "label", "prediction"],
    )


@pytest.fixture
def fraud_features() -> List[str]:
    return ["f1", "f2", "f3", "f4", "f5"]
