"""SHAP backend selection and full-population SHAP computation.

This module is the core fidelity safeguard: SHAP values are computed
against the actual Spark MLlib RF, never against a scikit-learn surrogate,
and they are computed for every observation in the input DataFrame, never
for a sample of it. The only sampling permitted anywhere in the framework
is the small background reference set (300-500 rows) used as the SHAP
baseline.

Notes
-----
Backends, in priority order:

1. ``native_shap``
    :class:`shap.TreeExplainer` against the Spark tree ensemble. The
    expensive scoring step is wrapped in a ``pandas_udf`` that broadcasts
    the explainer and processes partitions independently.
2. ``synapse``
    SynapseML's ``TabularSHAP``. Fully distributed and uses Spark's
    internal model representation directly.
3. ``distributed_udf``
    Pure ``pandas_udf`` fallback that approximates SHAP using marginal
    contributions against the broadcast background sample. No third-party
    SHAP dependency required.

The caller picks the backend via
``ErrorSHAPValidationFramework(shap_strategy=...)``; ``"auto"`` picks the
highest-priority importable backend.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.regression import RandomForestRegressionModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType

ErrorRFModel = Union[RandomForestRegressionModel, RandomForestClassificationModel]

VALID_STRATEGIES = ("auto", "native_shap", "synapse", "distributed_udf")
SHAP_VALUES_COL = "_shap_values"
DEFAULT_BACKGROUND_SIZE = 400


def _module_available(name: str) -> bool:
    """Return True when ``name`` can be imported in the current environment."""
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def detect_backend(preferred: str = "auto") -> str:
    """Resolve a strategy string to a concrete backend name.

    Parameters
    ----------
    preferred : str, default "auto"
        One of :data:`VALID_STRATEGIES`.

    Returns
    -------
    str
        Always one of ``"native_shap"``, ``"synapse"``, or
        ``"distributed_udf"``.

    Raises
    ------
    ValueError
        If ``preferred`` is not a valid strategy name.
    ImportError
        If a specific backend was requested but its dependencies are not
        importable.
    """
    if preferred not in VALID_STRATEGIES:
        raise ValueError(
            f"shap_strategy must be one of {VALID_STRATEGIES}, got {preferred!r}"
        )

    if preferred == "auto":
        if _module_available("shap"):
            return "native_shap"
        if _module_available("synapse.ml.explainers"):
            return "synapse"
        return "distributed_udf"

    if preferred == "native_shap" and not _module_available("shap"):
        raise ImportError(
            "shap_strategy='native_shap' requires `shap>=0.41`. "
            "Install with `pip install shap` or pick another strategy."
        )
    if preferred == "synapse" and not _module_available("synapse.ml.explainers"):
        raise ImportError(
            "shap_strategy='synapse' requires SynapseML. "
            "Install via the Maven coordinate on Databricks or pick another strategy."
        )
    return preferred


@dataclass
class SHAPStrategy:
    """Configuration object for SHAP computation.

    The strategy itself is stateless; bind it to a model with
    :meth:`compute_shap_values`.

    Attributes
    ----------
    strategy : str, default "auto"
        Requested strategy. Resolved into :attr:`resolved_backend` at
        construction time.
    background_size : int, default :data:`DEFAULT_BACKGROUND_SIZE`
        Number of rows in the SHAP baseline reference sample.
    seed : int, default 42
        Random seed for the background sample.
    resolved_backend : str
        Concrete backend chosen after resolution.
    """

    strategy: str = "auto"
    background_size: int = DEFAULT_BACKGROUND_SIZE
    seed: int = 42

    def __post_init__(self) -> None:
        """Resolve the requested strategy to a concrete backend name."""
        self.resolved_backend: str = detect_backend(self.strategy)

    def compute_shap_values(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        model: ErrorRFModel,
    ) -> DataFrame:
        """Add a ``_shap_values`` array column with one value per feature.

        Every observation in ``df`` is explained — there is no row sampling.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            DataFrame to attribute SHAP values to.
        feature_cols : sequence of str
            Feature columns in the order used by the RF model.
        model : ErrorRFModel
            Trained Spark MLlib RF.

        Returns
        -------
        pyspark.sql.DataFrame
            Same rows as ``df`` plus a ``_shap_values`` ``ArrayType[Double]``
            column.
        """
        backend = self.resolved_backend
        background = self._build_background(df, feature_cols)

        if backend == "native_shap":
            return self._compute_native_shap(df, feature_cols, model, background)
        if backend == "synapse":
            return self._compute_synapse(df, feature_cols, model)
        return self._compute_distributed_udf(df, feature_cols, model, background)

    def _build_background(
        self, df: DataFrame, feature_cols: Sequence[str]
    ) -> np.ndarray:
        """Sample a small background reference set used as the SHAP baseline.

        This is the only sampling allowed anywhere in the pipeline. The
        background is a reference distribution against which marginal
        contributions are measured. It is not the explained population.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Source DataFrame.
        feature_cols : sequence of str
            Feature columns to draw from.

        Returns
        -------
        numpy.ndarray
            ``(rows, n_features)`` background array.
        """
        n = df.count()
        size = min(self.background_size, max(50, n))
        fraction = min(1.0, float(size * 3) / max(n, 1))
        sample_pdf = (
            df.select(*feature_cols)
            .sample(withReplacement=False, fraction=fraction, seed=self.seed)
            .limit(size)
            .toPandas()
        )
        if sample_pdf.empty:
            sample_pdf = df.select(*feature_cols).limit(size).toPandas()
        return sample_pdf.astype(float).to_numpy()

    def _compute_native_shap(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        model: ErrorRFModel,
        background: np.ndarray,
    ) -> DataFrame:
        """Compute SHAP using ``shap.TreeExplainer`` inside a pandas_udf."""
        import shap  # type: ignore

        spark = df.sparkSession
        trees = self._extract_tree_dicts(model)
        bg_b = spark.sparkContext.broadcast(background)
        trees_b = spark.sparkContext.broadcast(trees)

        feat_list = list(feature_cols)

        def _udf(*cols: pd.Series) -> pd.Series:
            X = pd.concat(cols, axis=1).astype(float).to_numpy()
            tree_dicts = trees_b.value
            background_arr = bg_b.value
            explainer_model = {"trees": tree_dicts}
            explainer = shap.TreeExplainer(
                explainer_model,
                data=background_arr,
                feature_perturbation="interventional",
            )
            shap_vals = explainer.shap_values(X, check_additivity=False)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[-1]
            return pd.Series(list(shap_vals.tolist()))

        udf = F.pandas_udf(ArrayType(DoubleType()))(_udf)
        return df.withColumn(SHAP_VALUES_COL, udf(*[F.col(c) for c in feat_list]))

    @staticmethod
    def _extract_tree_dicts(model: ErrorRFModel) -> List[dict]:
        """Convert Spark trees into the dict shape ``shap.TreeExplainer`` expects.

        Parameters
        ----------
        model : ErrorRFModel
            Trained Spark MLlib RF.

        Returns
        -------
        list of dict
            One dict per tree with ``children_left``, ``children_right``,
            ``children_default``, ``features``, ``thresholds``, ``values``,
            and ``node_sample_weight`` arrays.
        """
        out: List[dict] = []
        for tree in model.trees:
            nodes = _parse_spark_tree(tree)
            n = len(nodes)
            children_left = np.full(n, -1, dtype=np.int64)
            children_right = np.full(n, -1, dtype=np.int64)
            features = np.full(n, -2, dtype=np.int64)
            thresholds = np.zeros(n, dtype=np.float64)
            values = np.zeros((n, 1), dtype=np.float64)
            node_sample_weight = np.ones(n, dtype=np.float64)
            for i, node in enumerate(nodes):
                if node["is_leaf"]:
                    values[i, 0] = node["prediction"]
                else:
                    features[i] = node["feature"]
                    thresholds[i] = node["threshold"]
                    children_left[i] = node["left"]
                    children_right[i] = node["right"]
            out.append(
                {
                    "children_left": children_left,
                    "children_right": children_right,
                    "children_default": children_left.copy(),
                    "features": features,
                    "thresholds": thresholds,
                    "values": values,
                    "node_sample_weight": node_sample_weight,
                }
            )
        return out

    def _compute_synapse(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        model: ErrorRFModel,
    ) -> DataFrame:
        """Compute SHAP using SynapseML's distributed ``TabularSHAP``."""
        from synapse.ml.explainers import TabularSHAP  # type: ignore

        out_col_struct = "_synapse_shap_struct"
        is_classifier = isinstance(model, RandomForestClassificationModel)
        target_col = "_error_prob_vec" if is_classifier else "_error_pred"
        if target_col not in df.columns:
            df = model.transform(df)

        explainer = (
            TabularSHAP()
            .setInputCols(list(feature_cols))
            .setOutputCol(out_col_struct)
            .setNumSamples(self.background_size)
            .setModel(model)
            .setTargetCol(target_col)
        )
        if is_classifier:
            explainer = explainer.setTargetClasses([1])

        explained = explainer.transform(df)
        return explained.withColumn(
            SHAP_VALUES_COL,
            F.expr(f"transform({out_col_struct}.shapValues[0], x -> double(x))"),
        )

    def _compute_distributed_udf(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        model: ErrorRFModel,
        background: np.ndarray,
    ) -> DataFrame:
        """Compute approximate SHAP via marginal contributions in a pandas_udf.

        For each feature ``j`` we compute the average change in the RF
        prediction when ``row[j]`` is overlaid onto each background row vs
        the unperturbed background prediction. This is interventional /
        marginal-style SHAP without permutation; it satisfies efficiency
        only approximately but is dependency-free and runs entirely inside
        Spark.
        """
        spark = df.sparkSession
        feat_list = list(feature_cols)
        tree_dicts = self._extract_tree_dicts(model)
        bg_b = spark.sparkContext.broadcast(background)
        trees_b = spark.sparkContext.broadcast(tree_dicts)
        is_classifier = isinstance(model, RandomForestClassificationModel)

        def _predict(trees: List[dict], X: np.ndarray) -> np.ndarray:
            preds = np.zeros(X.shape[0], dtype=np.float64)
            for tree in trees:
                preds += _walk_tree(tree, X)
            preds /= len(trees)
            if is_classifier:
                preds = np.clip(preds, 0.0, 1.0)
            return preds

        def _udf(*cols: pd.Series) -> pd.Series:
            X = pd.concat(cols, axis=1).astype(float).to_numpy()
            background_arr = bg_b.value
            tree_dicts_local = trees_b.value
            base_pred = _predict(tree_dicts_local, background_arr).mean()
            n_features = X.shape[1]
            n_rows = X.shape[0]
            shap_out = np.zeros((n_rows, n_features), dtype=np.float64)
            for j in range(n_features):
                replaced = np.repeat(background_arr[np.newaxis, :, :], n_rows, axis=0)
                replaced[:, :, j] = X[:, j : j + 1]
                replaced_flat = replaced.reshape(-1, n_features)
                preds = _predict(tree_dicts_local, replaced_flat).reshape(
                    n_rows, background_arr.shape[0]
                )
                shap_out[:, j] = preds.mean(axis=1) - base_pred
            return pd.Series(list(shap_out.tolist()))

        udf = F.pandas_udf(ArrayType(DoubleType()))(_udf)
        return df.withColumn(SHAP_VALUES_COL, udf(*[F.col(c) for c in feat_list]))


def _walk_tree(tree: dict, X: np.ndarray) -> np.ndarray:
    """Vectorised tree traversal returning leaf values for each row.

    Parameters
    ----------
    tree : dict
        Tree dict produced by :func:`SHAPStrategy._extract_tree_dicts`.
    X : numpy.ndarray
        ``(n_rows, n_features)`` feature matrix.

    Returns
    -------
    numpy.ndarray
        ``(n_rows,)`` array of leaf values.
    """
    n = X.shape[0]
    node = np.zeros(n, dtype=np.int64)
    children_left = tree["children_left"]
    children_right = tree["children_right"]
    features = tree["features"]
    thresholds = tree["thresholds"]
    values = tree["values"][:, 0]

    active = np.ones(n, dtype=bool)
    out = np.zeros(n, dtype=np.float64)
    while active.any():
        idx = np.where(active)[0]
        cur = node[idx]
        is_leaf = children_left[cur] == -1
        leaf_idx = idx[is_leaf]
        if leaf_idx.size:
            out[leaf_idx] = values[node[leaf_idx]]
            active[leaf_idx] = False
            idx = idx[~is_leaf]
            cur = node[idx]
            if idx.size == 0:
                break
        feat = features[cur]
        thr = thresholds[cur]
        vals = X[idx, feat]
        go_left = vals <= thr
        node[idx[go_left]] = children_left[cur[go_left]]
        node[idx[~go_left]] = children_right[cur[~go_left]]
    return out


def _parse_spark_tree(tree) -> List[dict]:
    """Parse Spark's DecisionTree ``toDebugString`` into a flat node list.

    The debug string is the only stable, language-agnostic representation
    exposed in PySpark < 3.4 for individual trees.

    Parameters
    ----------
    tree : pyspark.ml.tree.DecisionTreeModel
        A single tree from a fitted RF ensemble.

    Returns
    -------
    list of dict
        Node dicts with ``is_leaf``, ``feature``, ``threshold``, ``left``,
        ``right``, and ``prediction`` keys.

    Raises
    ------
    ValueError
        If the debug string is malformed.
    """
    debug = tree.toDebugString
    lines = [ln for ln in debug.splitlines() if ln.strip()]
    body = []
    for ln in lines:
        stripped = ln.lstrip(" ")
        if stripped.startswith(("If", "Else", "Predict:")):
            indent = len(ln) - len(stripped)
            body.append((indent, stripped))

    nodes: List[dict] = []

    def parse(idx: int, parent_indent: int) -> tuple:
        if idx >= len(body):
            raise ValueError("Truncated tree debug string")
        indent, content = body[idx]
        if content.startswith("Predict:"):
            value = float(content.split("Predict:", 1)[1].strip())
            node_id = len(nodes)
            nodes.append(
                {
                    "is_leaf": True,
                    "prediction": value,
                    "feature": -2,
                    "threshold": 0.0,
                    "left": -1,
                    "right": -1,
                }
            )
            return node_id, idx + 1
        if content.startswith("If"):
            inside = content[content.index("(") + 1 : content.rindex(")")]
            tokens = inside.replace("feature", "").strip().split()
            feat = int(tokens[0])
            op = tokens[1]
            thr_str = tokens[2]
            try:
                thr = float(thr_str)
                categorical_set: Optional[List[float]] = None
            except ValueError:
                if thr_str.startswith("{") and thr_str.endswith("}"):
                    categorical_set = [float(x) for x in thr_str[1:-1].split(",") if x]
                    thr = max(categorical_set)
                else:
                    raise
            node_id = len(nodes)
            nodes.append(
                {
                    "is_leaf": False,
                    "feature": feat,
                    "threshold": thr,
                    "op": op,
                    "left": -1,
                    "right": -1,
                    "prediction": 0.0,
                }
            )
            left_id, next_idx = parse(idx + 1, indent)
            nodes[node_id]["left"] = left_id
            if next_idx < len(body) and body[next_idx][1].startswith("Else"):
                right_id, next_idx = parse(next_idx + 1, indent)
                nodes[node_id]["right"] = right_id
            else:
                nodes[node_id]["right"] = left_id
            return node_id, next_idx
        raise ValueError(f"Unexpected node content: {content!r}")

    parse(0, -1)
    return nodes
