"""Seven-layer error diagnosis pipeline for ML models.

Designed for Databricks / PySpark environments but accepts plain pandas
DataFrames too. The only Spark-specific call is ``df.toPandas()``; everything
else runs on numpy / sklearn / shap.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

try:
    import shap as _shap
    _SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SHAP_AVAILABLE = False
    warnings.warn(
        "shap package not found — Layer 5 (TreeSHAP) will be skipped. "
        "Install with: pip install shap",
        ImportWarning,
        stacklevel=2,
    )

from .models import ClusterFinding, FeatureDiagnostic, ValidationReport

_EPS = 1e-9


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline class
# ══════════════════════════════════════════════════════════════════════════════

class ErrorDiagnosisPipeline:
    """Diagnose *where*, *how much*, and *why* a model fails.

    Parameters
    ----------
    feature_cols:
        Names of predictor columns present in the input DataFrame.
    label_col:
        Ground-truth target column (numeric; 0/1 for classification).
    prediction_col:
        Model output column — class label for classification, continuous value
        for regression.
    probability_col:
        Optional. Predicted positive-class probability for binary classifiers.
        When supplied, Layer 1 uses probability error instead of the hard
        misclassification flag.
    task_type:
        ``"classification"`` or ``"regression"``.
    primary_model:
        Optional sklearn-compatible fitted model.  When passed, Layer 5
        computes **dual SHAP**: one set explaining error-RF predictions, one
        explaining primary-model predictions inside each cluster.  Layer 6
        uses this to compute the importance mismatch score.
    n_clusters:
        Number of error neighbourhoods (KMeans clusters) to create in Layer 3.
    n_estimators:
        Number of trees in the error-predicting Random Forest (Layer 2).
        Cluster surrogates (Layer 5) use ``min(50, n_estimators)`` trees.
    max_cluster_sample:
        Maximum observations drawn from each cluster for TreeSHAP (Layer 5).
    random_state:
        Seed for reproducibility.
    bias_threshold:
        Mean-residual magnitude below which a cluster is labelled "balanced".
    importance_mismatch_threshold:
        Minimum ``error_rf_importance - primary_reliance`` to flag a feature
        as underweighted by the primary model.
    similarity_threshold:
        Cosine similarity cutoff above which two clusters are considered
        "related failure modes" (Layer 6).
    severity_weights:
        Dict overriding the default weights used in the Layer 7 severity
        formula.  Keys: ``mean_error``, ``cluster_size``, ``bias``,
        ``tail_risk``.  Values should sum to 1.
    """

    def __init__(
        self,
        feature_cols: List[str],
        label_col: str,
        prediction_col: str,
        *,
        probability_col: Optional[str] = None,
        task_type: str = "classification",
        primary_model: Optional[Any] = None,
        n_clusters: int = 10,
        n_estimators: int = 100,
        max_cluster_sample: int = 1000,
        random_state: int = 42,
        bias_threshold: float = 0.05,
        importance_mismatch_threshold: float = 0.03,
        similarity_threshold: float = 0.75,
        severity_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        if task_type not in ("classification", "regression"):
            raise ValueError("task_type must be 'classification' or 'regression'")

        self.feature_cols = list(feature_cols)
        self.label_col = label_col
        self.prediction_col = prediction_col
        self.probability_col = probability_col
        self.task_type = task_type
        self.primary_model = primary_model
        self.n_clusters = n_clusters
        self.n_estimators = n_estimators
        self.max_cluster_sample = max_cluster_sample
        self.random_state = random_state
        self.bias_threshold = bias_threshold
        self.importance_mismatch_threshold = importance_mismatch_threshold
        self.similarity_threshold = similarity_threshold
        self.severity_weights: Dict[str, float] = {
            "mean_error": 0.35,
            "cluster_size": 0.20,
            "bias": 0.25,
            "tail_risk": 0.20,
        }
        if severity_weights:
            self.severity_weights.update(severity_weights)

    # ──────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ──────────────────────────────────────────────────────────────────────────

    def fit_transform(self, df: Any) -> ValidationReport:
        """Run all seven layers and return a :class:`ValidationReport`.

        Parameters
        ----------
        df:
            pandas ``DataFrame`` **or** PySpark ``DataFrame`` containing at
            least ``feature_cols``, ``label_col``, and ``prediction_col``.
        """
        pdf = _to_pandas(df)
        X = pdf[self.feature_cols].to_numpy(dtype=float)
        y = pdf[self.label_col].to_numpy(dtype=float)
        y_pred = pdf[self.prediction_col].to_numpy(dtype=float)

        # ── Layer 1 ── error targets & signed residuals ───────────────────── #
        error_target, signed_residual = self._layer1(y, y_pred, pdf)

        # ── Layer 2 ── error-predicting RF + feature importances ─────────── #
        error_rf, importances = self._layer2(X, error_target)

        # ── Layer 3 ── leaf proxy vectors → KMeans clusters ──────────────── #
        cluster_labels = self._layer3(X, error_rf)

        # ── Layer 4 ── cluster statistical profiles ───────────────────────── #
        cluster_profiles = self._layer4(y, y_pred, error_target, signed_residual, cluster_labels)

        # ── Layer 5 ── per-cluster surrogate + TreeSHAP ───────────────────── #
        shap_by_cluster: Dict[int, Dict] = {}
        if _SHAP_AVAILABLE:
            shap_by_cluster = self._layer5(X, error_target, cluster_labels)

        # ── Layer 6 ── cosine similarity + per-feature diagnostics ─────────── #
        feature_diagnostics, sim_matrix = self._layer6(
            importances, shap_by_cluster, signed_residual, cluster_labels
        )

        # ── Layer 7 ── severity scoring + NL summaries ───────────────────── #
        cluster_findings, global_summary = self._layer7(
            cluster_profiles, shap_by_cluster, feature_diagnostics,
            sim_matrix, len(y),
        )

        return ValidationReport(
            task_type=self.task_type,
            n_observations=len(y),
            n_features=len(self.feature_cols),
            n_clusters=self.n_clusters,
            feature_names=self.feature_cols,
            global_mean_error=float(np.mean(error_target)),
            global_error_rf_importances=dict(
                zip(self.feature_cols, importances.tolist())
            ),
            cluster_findings=cluster_findings,
            feature_diagnostics=feature_diagnostics,
            cluster_similarity_matrix=sim_matrix,
            overall_bias_direction=_bias_label(
                float(np.mean(signed_residual)), self.bias_threshold
            ),
            summary=global_summary,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Layer implementations
    # ══════════════════════════════════════════════════════════════════════════

    # ── Layer 1 ── error target computation ──────────────────────────────── #

    def _layer1(
        self,
        y: np.ndarray,
        y_pred: np.ndarray,
        pdf: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute error target and signed residual per observation.

        Classification (probability available):
            error_target   = |prob_positive − label|   (probability error)
            signed_residual = prob_positive − label

        Classification (no probability):
            error_target   = (prediction ≠ label)       (misclassification flag)
            signed_residual = prediction − label

        Regression:
            error_target   = |prediction − label|       (absolute error)
            signed_residual = prediction − label
        """
        if self.task_type == "classification":
            if self.probability_col and self.probability_col in pdf.columns:
                prob = np.clip(
                    pdf[self.probability_col].to_numpy(dtype=float), _EPS, 1 - _EPS
                )
                error_target = np.abs(prob - y)
                signed_residual = prob - y
            else:
                error_target = (y_pred != y).astype(float)
                signed_residual = y_pred - y
        else:
            signed_residual = y_pred - y
            error_target = np.abs(signed_residual)

        return error_target, signed_residual

    # ── Layer 2 ── error-predicting Random Forest ─────────────────────────── #

    def _layer2(
        self,
        X: np.ndarray,
        error_target: np.ndarray,
    ) -> Tuple[RandomForestRegressor, np.ndarray]:
        """Train a Random Forest that predicts *error magnitude* from features.

        The resulting ``feature_importances_`` already answer "which features
        predict where the model breaks" before any SHAP computation.
        """
        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf.fit(X, error_target)
        return rf, rf.feature_importances_

    # ── Layer 3 ── leaf proxy clustering ─────────────────────────────────── #

    def _layer3(
        self,
        X: np.ndarray,
        error_rf: RandomForestRegressor,
    ) -> np.ndarray:
        """Cluster observations by their joint leaf-node path across all trees.

        ``rf.apply(X)`` produces an (n_samples, n_estimators) integer matrix
        where each entry is the leaf index reached by that sample in that tree.
        KMeans on this matrix groups observations that "fail the same way for
        the same reasons" — the error neighbourhoods.
        """
        leaf_matrix = error_rf.apply(X).astype(float)
        km = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        km.fit(leaf_matrix)
        return km.labels_

    # ── Layer 4 ── cluster statistical profiling ──────────────────────────── #

    def _layer4(
        self,
        y: np.ndarray,
        y_pred: np.ndarray,
        error_target: np.ndarray,
        signed_residual: np.ndarray,
        cluster_labels: np.ndarray,
    ) -> List[Dict]:
        """Compute size, error distribution, bias direction, and FP/FN rates."""
        profiles: List[Dict] = []
        for cid in range(self.n_clusters):
            mask = cluster_labels == cid
            if not mask.any():
                continue
            err = error_target[mask]
            res = signed_residual[mask]
            profile: Dict[str, Any] = {
                "cluster_id": cid,
                "size": int(mask.sum()),
                "mean_error": float(np.mean(err)),
                "median_error": float(np.median(err)),
                "p95_error": float(np.percentile(err, 95)),
                "mean_signed_residual": float(np.mean(res)),
                "bias_direction": _bias_label(float(np.mean(res)), self.bias_threshold),
                "false_positive_rate": None,
                "false_negative_rate": None,
            }
            if self.task_type == "classification":
                yc = y[mask]
                ypc = y_pred[mask]
                tp = float(np.sum((ypc == 1) & (yc == 1)))
                fp = float(np.sum((ypc == 1) & (yc == 0)))
                tn = float(np.sum((ypc == 0) & (yc == 0)))
                fn = float(np.sum((ypc == 0) & (yc == 1)))
                profile["false_positive_rate"] = fp / (fp + tn + _EPS)
                profile["false_negative_rate"] = fn / (fn + tp + _EPS)
            profiles.append(profile)
        return profiles

    # ── Layer 5 ── per-cluster surrogate + TreeSHAP ───────────────────────── #

    def _layer5(
        self,
        X: np.ndarray,
        error_target: np.ndarray,
        cluster_labels: np.ndarray,
    ) -> Dict[int, Dict]:
        """Sample each cluster, fit a local error surrogate, run TreeSHAP.

        The surrogate is a small Random Forest trained *within the cluster*
        to predict error magnitude.  TreeSHAP on the surrogate decomposes
        each observation's error prediction into per-feature contributions.

        When ``primary_model`` is provided, a second SHAP pass explains what
        the primary model is doing inside the same cluster (dual SHAP).
        """
        rng = np.random.default_rng(self.random_state)
        results: Dict[int, Dict] = {}

        for cid in range(self.n_clusters):
            all_idx = np.where(cluster_labels == cid)[0]
            if len(all_idx) < 2:
                continue

            sample_idx = (
                all_idx
                if len(all_idx) <= self.max_cluster_sample
                else rng.choice(all_idx, self.max_cluster_sample, replace=False)
            )
            X_cl = X[sample_idx]
            y_cl = error_target[sample_idx]

            surrogate = RandomForestRegressor(
                n_estimators=min(50, self.n_estimators),
                random_state=self.random_state,
                n_jobs=-1,
            )
            surrogate.fit(X_cl, y_cl)

            explainer = _shap.TreeExplainer(surrogate)
            error_shap = _coerce_shap_2d(explainer.shap_values(X_cl), class_idx=0)

            results[cid] = {
                "error_shap": error_shap,   # (n_sample, n_features)
                "sample_idx": sample_idx,
                "X_sample": X_cl,
                "primary_shap": (
                    self._primary_shap(X_cl) if self.primary_model is not None else None
                ),
            }

        return results

    def _primary_shap(self, X_cl: np.ndarray) -> Optional[np.ndarray]:
        """Attempt TreeSHAP on the primary model; fall back to a surrogate."""
        # Direct TreeSHAP (works for sklearn tree ensembles)
        try:
            explainer = _shap.TreeExplainer(self.primary_model)
            return _coerce_shap_2d(explainer.shap_values(X_cl), class_idx=1)
        except Exception:
            pass

        # Surrogate fallback: fit an RF on primary model outputs, then SHAP that
        try:
            y_hat = np.asarray(self.primary_model.predict(X_cl), dtype=float)
            surrogate = RandomForestRegressor(
                n_estimators=50, random_state=self.random_state, n_jobs=-1
            )
            surrogate.fit(X_cl, y_hat)
            explainer = _shap.TreeExplainer(surrogate)
            return _coerce_shap_2d(explainer.shap_values(X_cl), class_idx=0)
        except Exception:
            return None

    # ── Layer 6 ── cosine similarity + per-feature diagnostics ───────────── #

    def _layer6(
        self,
        importances: np.ndarray,
        shap_by_cluster: Dict[int, Dict],
        signed_residual: np.ndarray,
        cluster_labels: np.ndarray,
    ) -> Tuple[List[FeatureDiagnostic], Optional[np.ndarray]]:
        """Build the cluster similarity matrix and per-feature diagnostics.

        Cosine similarity is computed between each pair of clusters' mean
        |SHAP| vectors so that related failure modes can be linked together.

        Per-feature diagnostics capture:
        - SHAP direction: does this feature push error up or down?
        - Bias contribution: Pearson r between feature SHAP and signed residual.
        - Importance mismatch: how much more does the error RF weight this
          feature compared with the primary model?
        """
        n_feat = len(self.feature_cols)
        cluster_ids = sorted(shap_by_cluster.keys())

        # ── cosine similarity ────────────────────────────────────────────── #
        shap_profiles: Dict[int, np.ndarray] = {
            cid: np.mean(np.abs(shap_by_cluster[cid]["error_shap"]), axis=0)
            for cid in cluster_ids
        }

        sim_matrix: Optional[np.ndarray] = None
        if len(cluster_ids) >= 2:
            sim = np.zeros((self.n_clusters, self.n_clusters))
            for i in cluster_ids:
                sim[i, i] = 1.0
                pi = shap_profiles[i]
                for j in cluster_ids:
                    if j <= i:
                        continue
                    pj = shap_profiles[j]
                    denom = np.linalg.norm(pi) * np.linalg.norm(pj)
                    val = float(np.dot(pi, pj) / denom) if denom > 0 else 0.0
                    sim[i, j] = sim[j, i] = val
            sim_matrix = sim

        # ── aggregate error SHAP + residuals across all sampled obs ───────── #
        if cluster_ids:
            agg_error_shap = np.vstack(
                [shap_by_cluster[c]["error_shap"] for c in cluster_ids]
            )
            agg_residuals = np.concatenate(
                [signed_residual[shap_by_cluster[c]["sample_idx"]] for c in cluster_ids]
            )
        else:
            agg_error_shap = np.zeros((1, n_feat))
            agg_residuals = np.zeros(1)

        primary_reliance = self._primary_reliance(shap_by_cluster, cluster_ids, n_feat)
        imp_p75 = float(np.percentile(importances, 75))

        # ── per-feature loop ─────────────────────────────────────────────── #
        diagnostics: List[FeatureDiagnostic] = []
        for fi, fname in enumerate(self.feature_cols):
            shap_col = agg_error_shap[:, fi]
            mean_shap = float(np.mean(shap_col))

            if mean_shap > 0.005:
                direction = "increases_error"
            elif mean_shap < -0.005:
                direction = "decreases_error"
            else:
                direction = "neutral"

            bias_contrib = 0.0
            if len(shap_col) > 5:
                try:
                    r, _ = pearsonr(shap_col, agg_residuals)
                    bias_contrib = float(r) if not np.isnan(r) else 0.0
                except Exception:
                    pass

            err_imp = float(importances[fi])
            prim_rel = (
                float(primary_reliance[fi]) if primary_reliance is not None else None
            )
            mismatch = err_imp - (prim_rel if prim_rel is not None else err_imp)

            is_prob = (err_imp >= imp_p75 and abs(bias_contrib) > 0.10) or (
                mismatch > self.importance_mismatch_threshold
            )

            reason: Optional[str] = None
            if is_prob:
                parts: List[str] = []
                if err_imp >= imp_p75 and abs(bias_contrib) > 0.10:
                    bd = "upward" if bias_contrib > 0 else "downward"
                    parts.append(
                        f"high error-RF importance ({err_imp:.3f}) with {bd} "
                        f"bias contribution ({bias_contrib:+.3f})"
                    )
                if mismatch > self.importance_mismatch_threshold:
                    parts.append(
                        f"underweighted by primary model (mismatch {mismatch:.3f})"
                    )
                reason = "; ".join(parts)

            diagnostics.append(FeatureDiagnostic(
                feature_name=fname,
                error_rf_importance=err_imp,
                primary_model_importance=prim_rel,
                importance_mismatch_score=mismatch,
                mean_shap_error=mean_shap,
                shap_direction=direction,
                bias_contribution=bias_contrib,
                is_problematic=is_prob,
                problematic_reason=reason,
            ))

        return diagnostics, sim_matrix

    def _primary_reliance(
        self,
        shap_by_cluster: Dict[int, Dict],
        cluster_ids: List[int],
        n_feat: int,
    ) -> Optional[np.ndarray]:
        """Return a normalized per-feature reliance vector for the primary model.

        Preference order:
        1. Mean |SHAP| from dual-SHAP values collected in Layer 5 (normalized).
        2. ``primary_model.feature_importances_`` if available.
        3. None if the primary model was not supplied or cannot be interrogated.
        """
        if self.primary_model is None:
            return None

        all_ps: List[np.ndarray] = []
        for cid in cluster_ids:
            ps = shap_by_cluster[cid].get("primary_shap")
            if ps is not None:
                all_ps.append(np.abs(ps))

        if all_ps:
            raw = np.mean(np.vstack(all_ps), axis=0)
            total = raw.sum()
            return raw / total if total > 0 else raw

        if hasattr(self.primary_model, "feature_importances_"):
            fi = np.asarray(self.primary_model.feature_importances_)
            if fi.shape[0] == n_feat:
                return fi

        return None

    # ── Layer 7 ── severity scoring + natural-language output ────────────── #

    def _layer7(
        self,
        cluster_profiles: List[Dict],
        shap_by_cluster: Dict[int, Dict],
        feature_diagnostics: List[FeatureDiagnostic],
        sim_matrix: Optional[np.ndarray],
        n_total: int,
    ) -> Tuple[List[ClusterFinding], str]:
        """Score each cluster's severity and generate human-readable findings."""
        fd_by_name: Dict[str, FeatureDiagnostic] = {
            fd.feature_name: fd for fd in feature_diagnostics
        }

        # Normalise error magnitudes across clusters for 0-1 severity scoring
        mean_errors = np.array([p["mean_error"] for p in cluster_profiles])
        p95_errors = np.array([p["p95_error"] for p in cluster_profiles])
        max_me = float(mean_errors.max()) if mean_errors.size and mean_errors.max() > 0 else 1.0
        max_p95 = float(p95_errors.max()) if p95_errors.size and p95_errors.max() > 0 else 1.0

        w = self.severity_weights
        findings: List[ClusterFinding] = []

        for prof in cluster_profiles:
            cid = prof["cluster_id"]
            size = prof["size"]
            fraction = size / n_total

            # Weighted severity score (0–1)
            norm_err = prof["mean_error"] / max_me
            norm_p95 = prof["p95_error"] / max_p95
            norm_bias = min(abs(prof["mean_signed_residual"]), 1.0)
            severity = float(np.clip(
                w["mean_error"] * norm_err
                + w["cluster_size"] * min(fraction * 5.0, 1.0)
                + w["bias"] * norm_bias
                + w["tail_risk"] * norm_p95,
                0.0, 1.0,
            ))

            # SHAP profiles
            shap_profile: Dict[str, float] = {}
            primary_shap_profile: Optional[Dict[str, float]] = None
            top_features: List[str] = []

            if cid in shap_by_cluster:
                es = shap_by_cluster[cid]["error_shap"]
                mean_abs = np.mean(np.abs(es), axis=0)
                shap_profile = {
                    f: float(np.mean(es[:, i]))
                    for i, f in enumerate(self.feature_cols)
                }
                top_idx = np.argsort(mean_abs)[::-1][:5]
                top_features = [self.feature_cols[i] for i in top_idx]

                ps = shap_by_cluster[cid].get("primary_shap")
                if ps is not None:
                    primary_shap_profile = {
                        f: float(np.mean(ps[:, i]))
                        for i, f in enumerate(self.feature_cols)
                    }

            # Related clusters via cosine similarity
            related: List[int] = []
            if sim_matrix is not None and cid < sim_matrix.shape[0]:
                for other in range(self.n_clusters):
                    if other != cid and sim_matrix[cid, other] >= self.similarity_threshold:
                        related.append(other)

            findings.append(ClusterFinding(
                cluster_id=cid,
                size=size,
                fraction_of_data=fraction,
                mean_error=prof["mean_error"],
                median_error=prof["median_error"],
                p95_error=prof["p95_error"],
                mean_signed_residual=prof["mean_signed_residual"],
                bias_direction=prof["bias_direction"],
                false_positive_rate=prof.get("false_positive_rate"),
                false_negative_rate=prof.get("false_negative_rate"),
                top_error_features=top_features,
                shap_profile=shap_profile,
                primary_shap_profile=primary_shap_profile,
                severity_score=severity,
                root_cause_summary=_build_root_cause(prof, top_features, fd_by_name, n_total),
                recommendations=_build_recommendations(
                    prof, top_features, fd_by_name, fraction,
                    self.importance_mismatch_threshold,
                ),
                related_clusters=related,
            ))

        findings.sort(key=lambda f: f.severity_score, reverse=True)

        prob_feats = [fd for fd in feature_diagnostics if fd.is_problematic]
        return findings, _build_global_summary(findings, prob_feats, n_total)


# ══════════════════════════════════════════════════════════════════════════════
# Module-level helpers (pure functions)
# ══════════════════════════════════════════════════════════════════════════════

def _coerce_shap_2d(sv: Any, class_idx: int = 1) -> np.ndarray:
    """Return SHAP values as a 2D array (n_samples, n_features).

    Handles three formats emitted by different SHAP versions:
    - list of arrays  → take ``sv[class_idx]``
    - 3-D ndarray     → take ``sv[:, :, class_idx]``
    - 2-D ndarray     → returned as-is
    """
    if isinstance(sv, list):
        sv = sv[min(class_idx, len(sv) - 1)]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, min(class_idx, sv.shape[2] - 1)]
    return sv


def _to_pandas(df: Any) -> pd.DataFrame:
    if hasattr(df, "toPandas"):          # PySpark DataFrame
        return df.toPandas()
    if isinstance(df, pd.DataFrame):
        return df.copy()
    raise TypeError(f"Unsupported DataFrame type: {type(df).__name__}")


def _bias_label(mean_residual: float, threshold: float = 0.05) -> str:
    if mean_residual > threshold:
        return "overestimate"
    if mean_residual < -threshold:
        return "underestimate"
    return "balanced"


def _build_root_cause(
    prof: Dict,
    top_features: List[str],
    fd_by_name: Dict[str, FeatureDiagnostic],
    n_total: int,
) -> str:
    cid = prof["cluster_id"]
    size = prof["size"]
    frac = size / n_total
    bias = prof["bias_direction"]
    mean_err = prof["mean_error"]
    feat_str = ", ".join(top_features[:3]) if top_features else "undetermined features"

    bias_phrase = {
        "overestimate": "systematic overprediction",
        "underestimate": "systematic underprediction",
        "balanced": "no directional bias",
    }.get(bias, "mixed bias pattern")

    parts = [
        f"Cluster {cid} ({size:,} obs, {frac:.1%} of data) has mean error {mean_err:.4f} "
        f"with {bias_phrase} (mean residual {prof['mean_signed_residual']:+.4f}).",
        f"Primary error drivers: {feat_str}.",
    ]

    flagged = [f for f in top_features if fd_by_name.get(f) and fd_by_name[f].is_problematic]
    if flagged:
        parts.append(f"Flagged as problematic: {', '.join(flagged)}.")

    return " ".join(parts)


def _build_recommendations(
    prof: Dict,
    top_features: List[str],
    fd_by_name: Dict[str, FeatureDiagnostic],
    fraction: float,
    mismatch_threshold: float,
) -> List[str]:
    recs: List[str] = []
    bias = prof["bias_direction"]

    if bias == "overestimate":
        recs.append(
            "Apply a downward correction or segment-level recalibration "
            "to address systematic overprediction."
        )
    elif bias == "underestimate":
        recs.append(
            "Apply an upward correction or segment-level recalibration "
            "to address systematic underprediction."
        )

    fpr = prof.get("false_positive_rate")
    fnr = prof.get("false_negative_rate")
    if fpr is not None and fpr > 0.20:
        recs.append(
            f"High false-positive rate ({fpr:.1%}): raise the decision threshold "
            "for this segment."
        )
    if fnr is not None and fnr > 0.20:
        recs.append(
            f"High false-negative rate ({fnr:.1%}): lower the decision threshold "
            "for this segment."
        )

    for feat in top_features[:3]:
        fd = fd_by_name.get(feat)
        if fd is None:
            continue
        if fd.importance_mismatch_score > mismatch_threshold:
            recs.append(
                f"'{feat}' is underweighted by the primary model "
                f"(mismatch {fd.importance_mismatch_score:.3f}); "
                "consider adding it more prominently."
            )
        if abs(fd.bias_contribution) > 0.15:
            direction = "over" if fd.bias_contribution > 0 else "under"
            level = "high" if fd.bias_contribution > 0 else "low"
            recs.append(
                f"'{feat}' drives systematic {direction}prediction; "
                f"investigate model behaviour at {level} values."
            )

    if fraction > 0.15:
        recs.append(
            f"This cluster covers {fraction:.1%} of all observations — "
            "a high-priority fix with broad impact."
        )

    if not recs:
        recs.append("No urgent action required; monitor this cluster for future drift.")

    return recs


def _build_global_summary(
    findings: List[ClusterFinding],
    problematic_features: List[FeatureDiagnostic],
    n_total: int,
) -> str:
    high_sev = [f for f in findings if f.severity_score >= 0.60]
    top = findings[0] if findings else None
    feat_names = [fd.feature_name for fd in problematic_features[:3]]

    parts = [
        f"Error diagnosis complete: {len(findings)} cluster(s) across {n_total:,} observations."
    ]
    if high_sev:
        parts.append(f"{len(high_sev)} cluster(s) reach high severity (>=0.60).")
    if top:
        parts.append(
            f"Most severe: Cluster {top.cluster_id} "
            f"(severity {top.severity_score:.2f}, mean error {top.mean_error:.4f}, "
            f"{top.bias_direction} bias)."
        )
    if feat_names:
        parts.append(f"Globally problematic features: {', '.join(feat_names)}.")
    return " ".join(parts)


# Re-export for convenience
__all__ = ["ErrorDiagnosisPipeline"]
