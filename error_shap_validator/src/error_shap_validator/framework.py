"""Top-level orchestrator for the Error-Aware RF + SHAP validation pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from error_shap_validator.diagnostics import (
    build_cluster_profiles,
    build_feature_diagnostics,
    cross_cluster_similarity,
)
from error_shap_validator.error_rf import train_error_rf
from error_shap_validator.error_targets import compute_error_target
from error_shap_validator.leaf_clustering import (
    cluster_leaf_vectors,
    extract_leaf_vectors,
)
from error_shap_validator.models import ClusterFinding, ValidationReport
from error_shap_validator.reporting import (
    export_findings_to_pandas,
    print_cluster_shap_detail,
    render_console_report,
)
from error_shap_validator.severity import (
    build_executive_summary,
    compute_severity,
    detect_systemic_issues,
    generate_recommendation,
    generate_root_cause_summary,
    rank_findings,
)
from error_shap_validator.shap_aggregation import (
    aggregate_cluster_shap,
    explode_shap_columns,
)
from error_shap_validator.shap_strategy import SHAPStrategy
from error_shap_validator.stability import StabilityResult
from error_shap_validator.stability import run_stability_test as _run_stability_test


def _print_step(step: int, total: int, msg: str, indent: bool = False) -> None:
    """Print a stage progress line."""
    prefix = f"[{step}/{total}]" if not indent else "      "
    print(f"{prefix} {msg}")


class ErrorSHAPValidationFramework:
    """End-to-end validation framework.

    Construct once, call :py:meth:`run_full_validation` per dataset. The
    framework keeps the enriched DataFrame in memory after a run so callers
    can drill down via :py:meth:`get_cluster_data` or
    :py:meth:`print_cluster_shap_detail`.

    Parameters
    ----------
    model_type : str, default "regression"
        Either ``"regression"`` or ``"classification"``.
    error_metric : str, default "absolute_residual"
        Error metric name from
        :mod:`error_shap_validator.error_targets`.
    n_trees : int, default 200
        Number of trees in the secondary error RF.
    max_depth : int, default 8
        Maximum tree depth.
    n_clusters : int, default 5
        Number of error clusters.
    clustering_method : str, default "kmeans"
        Clustering algorithm; ``"kmeans"`` or ``"bisecting"``.
    shap_strategy : str, default "auto"
        SHAP backend; ``"auto"``, ``"native_shap"``, ``"synapse"``, or
        ``"distributed_udf"``.
    shap_background_size : int, default 400
        SHAP baseline reference sample size.
    min_error_prevalence : float, default 0.005
        Minimum error rate when ``misclassification`` is selected.
    classification_threshold : float, default 0.5
        Decision threshold for the ``misclassification`` metric.
    seed : int, default 42
        Random seed.
    verbose : bool, default True
        Print progress lines per stage.
    """

    def __init__(
        self,
        model_type: str = "regression",
        error_metric: str = "absolute_residual",
        n_trees: int = 200,
        max_depth: int = 8,
        n_clusters: int = 5,
        clustering_method: str = "kmeans",
        shap_strategy: str = "auto",
        shap_background_size: int = 400,
        min_error_prevalence: float = 0.005,
        classification_threshold: float = 0.5,
        seed: int = 42,
        verbose: bool = True,
    ) -> None:
        self.model_type = model_type
        self.error_metric = error_metric
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.n_clusters = n_clusters
        self.clustering_method = clustering_method
        self.shap_strategy = shap_strategy
        self.shap_background_size = shap_background_size
        self.min_error_prevalence = min_error_prevalence
        self.classification_threshold = classification_threshold
        self.seed = seed
        self.verbose = verbose

        self._enriched_df: Optional[DataFrame] = None
        self._report: Optional[ValidationReport] = None
        self._feature_cols: Optional[List[str]] = None
        self._label_col: Optional[str] = None
        self._pred_col: Optional[str] = None
        self._error_rf_model = None
        self._cluster_model = None

    def run_full_validation(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        label_col: str,
        prediction_col: str,
        uid_col: Optional[str] = None,
        primary_model_object: Optional[Any] = None,
        time_col: Optional[str] = None,
        primary_reliance: Optional[Dict[str, float]] = None,
    ) -> ValidationReport:
        """Run all seven pipeline stages and return a :class:`ValidationReport`.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Spark DataFrame with features, label, primary-model prediction.
        feature_cols : sequence of str
            Ordered feature column names.
        label_col : str
            Ground-truth column name.
        prediction_col : str
            Primary-model prediction column. For classification this should
            be the predicted positive-class probability.
        uid_col : str, optional
            Optional unique row id; reserved for future use.
        primary_model_object : object, optional
            Reserved for future direct primary-model SHAP integration.
        time_col : str, optional
            Optional time column for downstream temporal analysis.
        primary_reliance : dict of str to float, optional
            ``{feature: importance}`` proxy for primary-model feature use.
            Falls back to a global SHAP-based proxy when absent.

        Returns
        -------
        ValidationReport
            Severity-ranked findings, global feature importances and
            mismatches, systemic issues, and an executive summary.
        """
        feature_cols = list(feature_cols)
        self._feature_cols = feature_cols
        self._label_col = label_col
        self._pred_col = prediction_col

        total_steps = 7
        if self.verbose:
            _print_step(1, total_steps, "Computing error targets...")
        with_target = compute_error_target(
            df,
            label_col,
            prediction_col,
            self.model_type,
            self.error_metric,
            classification_threshold=self.classification_threshold,
            min_error_prevalence=self.min_error_prevalence,
        )
        with_target = with_target.cache()
        n_obs = with_target.count()
        positive_class_total = 0
        if self.model_type == "classification":
            positive_class_total = with_target.filter(F.col(label_col) == 1).count()
            if self.verbose:
                rate = (positive_class_total / n_obs * 100.0) if n_obs else 0.0
                _print_step(
                    1,
                    total_steps,
                    f"Positive class count: {positive_class_total:,} ({rate:.2f}%)",
                    indent=True,
                )

        if self.verbose:
            _print_step(2, total_steps, "Training error-predicting Random Forest...")
        rf_result = train_error_rf(
            with_target,
            feature_cols,
            self.model_type,
            self.error_metric,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            seed=self.seed,
        )
        self._error_rf_model = rf_result.model

        if self.verbose:
            _print_step(3, total_steps, "Extracting leaf vectors and clustering...")
        with_leaves = extract_leaf_vectors(
            rf_result.enriched_df, feature_cols, rf_result.model
        )
        clustered, cluster_model = cluster_leaf_vectors(
            with_leaves,
            "_leaf_vector",
            self.n_clusters,
            self.clustering_method,
            seed=self.seed,
        )
        self._cluster_model = cluster_model
        clustered = clustered.cache()

        if self.verbose:
            _print_step(4, total_steps, "Computing SHAP values (full population)...")
        strategy = SHAPStrategy(
            strategy=self.shap_strategy,
            background_size=self.shap_background_size,
            seed=self.seed,
        )
        if self.verbose:
            _print_step(
                4,
                total_steps,
                f"SHAP backend: {strategy.resolved_backend}",
                indent=True,
            )
        shap_df = strategy.compute_shap_values(clustered, feature_cols, rf_result.model)
        shap_df = explode_shap_columns(shap_df, feature_cols)
        shap_df = shap_df.cache()

        if self.verbose:
            _print_step(5, total_steps, "Profiling error clusters...")
        profiles = build_cluster_profiles(
            shap_df,
            label_col,
            prediction_col,
            self.model_type,
            classification_threshold=self.classification_threshold,
        )

        if self.verbose:
            _print_step(
                6,
                total_steps,
                "Building feature diagnostics and cross-cluster analysis...",
            )
        _, cluster_stats = aggregate_cluster_shap(
            shap_df,
            feature_cols,
            label_col=label_col,
        )
        importances_dict = {f: imp for f, imp in rf_result.feature_importances}
        diagnostics_by_cluster = build_feature_diagnostics(
            cluster_stats,
            importances_dict,
            primary_reliance=primary_reliance,
            feature_cols=feature_cols,
        )
        related = cross_cluster_similarity(diagnostics_by_cluster)

        if self.verbose:
            _print_step(
                7,
                total_steps,
                "Generating severity rankings and recommendations...",
            )
        portfolio_mean_error = sum(p.mean_error * p.n_obs for p in profiles) / max(
            sum(p.n_obs for p in profiles), 1
        )
        has_classification = self.model_type == "classification"
        findings: List[ClusterFinding] = []
        for prof in profiles:
            cid = prof.cluster_id
            drivers = sorted(
                diagnostics_by_cluster.get(cid, []),
                key=lambda d: d.mean_abs_shap,
                reverse=True,
            )
            severity = compute_severity(prof, portfolio_mean_error, has_classification)
            related_for_c = related.get(cid, [])
            root_cause = generate_root_cause_summary(
                prof, drivers, related_for_c, has_classification
            )
            recommendation = generate_recommendation(
                prof, drivers, severity, related_for_c, has_classification
            )
            findings.append(
                ClusterFinding(
                    cluster_id=cid,
                    profile=prof,
                    severity_score=severity,
                    severity_rank=0,
                    top_drivers=drivers,
                    root_cause_summary=root_cause,
                    recommendation=recommendation,
                    related_clusters=related_for_c,
                )
            )
        rank_findings(findings)

        global_mismatches = self._global_mismatches(
            importances_dict, primary_reliance, cluster_stats
        )
        systemic = detect_systemic_issues(
            global_mismatches, findings, has_classification
        )
        total_fn = sum(p.false_negatives for p in profiles)
        total_fp = sum(p.false_positives for p in profiles)
        exec_summary = build_executive_summary(
            findings,
            n_obs,
            has_classification,
            portfolio_mean_error,
            positive_class_total,
            total_fn,
            total_fp,
        )

        report = ValidationReport(
            findings=findings,
            global_feature_importances_error_rf=importances_dict,
            global_importance_mismatches=global_mismatches,
            systemic_issues=systemic,
            executive_summary=exec_summary,
            model_type=self.model_type,
            error_metric=self.error_metric,
            n_clusters=self.n_clusters,
            total_observations=n_obs,
            positive_class_total=positive_class_total,
            total_false_negatives=total_fn,
            total_false_positives=total_fp,
        )
        self._enriched_df = shap_df
        self._report = report
        return report

    def get_enriched_dataframe(self) -> DataFrame:
        """Return the SHAP-enriched DataFrame from the most recent run.

        Returns
        -------
        pyspark.sql.DataFrame
            DataFrame with cluster ids and per-feature SHAP columns.

        Raises
        ------
        RuntimeError
            If :meth:`run_full_validation` has not been called yet.
        """
        if self._enriched_df is None:
            raise RuntimeError("Run run_full_validation() first.")
        return self._enriched_df

    def get_cluster_data(self, cluster_id: int) -> DataFrame:
        """Return the enriched rows for a single cluster.

        Parameters
        ----------
        cluster_id : int
            Cluster id of interest.

        Returns
        -------
        pyspark.sql.DataFrame
            Subset of the enriched DataFrame.
        """
        df = self.get_enriched_dataframe()
        return df.filter(F.col("_error_cluster") == int(cluster_id))

    def run_stability_test(
        self,
        df: DataFrame,
        feature_cols: Sequence[str],
        label_col: str,
        prediction_col: str,
        n_iterations: int = 5,
        sample_fraction: float = 0.7,
        stratify_col: Optional[str] = None,
        uid_col: Optional[str] = None,
    ) -> StabilityResult:
        """Run a bootstrap stability test using this framework's settings.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Source DataFrame.
        feature_cols : sequence of str
            Feature columns.
        label_col, prediction_col : str
            Ground-truth and prediction column names.
        n_iterations : int, default 5
            Bootstrap iteration count.
        sample_fraction : float, default 0.7
            Subsample fraction per iteration.
        stratify_col : str, optional
            When given, sample classes independently to preserve class
            ratios in every iteration.
        uid_col : str, optional
            Optional row identifier.

        Returns
        -------
        StabilityResult
            Aggregate and per-cluster agreement plus rating.
        """
        return _run_stability_test(
            df=df,
            feature_cols=list(feature_cols),
            label_col=label_col,
            pred_col=prediction_col,
            model_type=self.model_type,
            error_metric=self.error_metric,
            n_iterations=n_iterations,
            sample_fraction=sample_fraction,
            n_clusters=self.n_clusters,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            clustering_method=self.clustering_method,
            seed=self.seed,
            stratify_col=stratify_col,
            uid_col=uid_col,
        )

    def generate_validation_report(self, width: int = 100) -> str:
        """Print and return the console report.

        Parameters
        ----------
        width : int, default 100
            Console width in characters.

        Returns
        -------
        str
            The full report text.
        """
        if self._report is None:
            raise RuntimeError("Run run_full_validation() first.")
        report_text = render_console_report(self._report, width=width)
        print(report_text)
        return report_text

    def print_cluster_shap_detail(self, cluster_id: int) -> str:
        """Print and return per-feature SHAP detail for a cluster.

        Parameters
        ----------
        cluster_id : int
            Cluster id to drill into.

        Returns
        -------
        str
            The detail text.

        Raises
        ------
        KeyError
            If ``cluster_id`` is not present in the report.
        """
        if self._report is None:
            raise RuntimeError("Run run_full_validation() first.")
        finding = next(
            (f for f in self._report.findings if f.cluster_id == cluster_id), None
        )
        if finding is None:
            raise KeyError(f"Cluster {cluster_id} not found in report.")
        text = print_cluster_shap_detail(finding)
        print(text)
        return text

    def export_findings_to_pandas(self) -> pd.DataFrame:
        """Return findings flattened to a one-row-per-(cluster, feature) DataFrame."""
        if self._report is None:
            raise RuntimeError("Run run_full_validation() first.")
        return export_findings_to_pandas(self._report)

    @staticmethod
    def _global_mismatches(
        error_rf_importances: Dict[str, float],
        primary_reliance: Optional[Dict[str, float]],
        cluster_stats,
    ) -> Dict[str, float]:
        """Compute global per-feature ``error_rf - primary_reliance`` deltas."""
        total_imp = sum(abs(v) for v in error_rf_importances.values()) or 1.0
        erf_norm = {k: abs(v) / total_imp for k, v in error_rf_importances.items()}
        if primary_reliance is None:
            totals: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for s in cluster_stats:
                totals[s.feature] = totals.get(s.feature, 0.0) + s.mean_abs_shap
                counts[s.feature] = counts.get(s.feature, 0) + 1
            raw = {f: (totals[f] / counts[f]) for f in totals}
            denom = sum(raw.values()) or 1.0
            primary_reliance = {f: raw[f] / denom for f in raw}
        else:
            denom = sum(abs(v) for v in primary_reliance.values()) or 1.0
            primary_reliance = {k: abs(v) / denom for k, v in primary_reliance.items()}
        return {
            f: float(erf_norm.get(f, 0.0) - primary_reliance.get(f, 0.0))
            for f in erf_norm
        }


def validate_model(
    df: DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    prediction_col: str,
    model_type: str = "regression",
    error_metric: Optional[str] = None,
    n_clusters: int = 5,
    shap_strategy: str = "auto",
    stratify_stability: bool = True,
    run_stability: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the full validation pipeline as a one-call convenience entrypoint.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        DataFrame with features, label, and primary-model prediction.
    feature_cols : sequence of str
        Feature columns.
    label_col, prediction_col : str
        Column names for ground truth and primary-model prediction.
    model_type : str, default "regression"
        Either ``"regression"`` or ``"classification"``.
    error_metric : str, optional
        Defaults to ``"absolute_residual"`` for regression and
        ``"probability_error"`` for classification.
    n_clusters : int, default 5
        Number of error clusters.
    shap_strategy : str, default "auto"
        SHAP backend.
    stratify_stability : bool, default True
        Stratify the bootstrap stability test on ``label_col`` so the class
        ratio is preserved every iteration.
    run_stability : bool, default False
        Whether to run the stability test as well.
    seed : int, default 42
        Random seed.

    Returns
    -------
    dict
        Keys ``framework`` (the constructed framework instance), ``report``
        (the :class:`ValidationReport`), and optionally ``stability``.
    """
    if error_metric is None:
        error_metric = (
            "absolute_residual" if model_type == "regression" else "probability_error"
        )
    fw = ErrorSHAPValidationFramework(
        model_type=model_type,
        error_metric=error_metric,
        n_clusters=n_clusters,
        shap_strategy=shap_strategy,
        seed=seed,
    )
    report = fw.run_full_validation(df, feature_cols, label_col, prediction_col)
    out: Dict[str, Any] = {"framework": fw, "report": report}
    if run_stability:
        out["stability"] = fw.run_stability_test(
            df,
            feature_cols,
            label_col,
            prediction_col,
            stratify_col=label_col if stratify_stability else None,
        )
    return out
