"""Console reporting and pandas export.

The console report uses box-drawing characters and is intended to be
readable in a Databricks notebook cell or a plain terminal. The pandas
export flattens findings into one row per ``(cluster, feature)`` for
easy downstream analytics or dashboard ingestion.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from error_shap_validator.models import (
    ClusterFinding,
    FeatureDiagnostic,
    ValidationReport,
)

HBAR = "─"
DOUBLE = "═"


def _box_top(width: int) -> str:
    """Top border of a box of total ``width``."""
    return "┌" + HBAR * (width - 2) + "┐"


def _box_bottom(width: int) -> str:
    """Bottom border of a box of total ``width``."""
    return "└" + HBAR * (width - 2) + "┘"


def _box_mid(width: int) -> str:
    """Mid divider of a box of total ``width``."""
    return "├" + HBAR * (width - 2) + "┤"


def _box_line(text: str, width: int) -> str:
    """Render one boxed line truncated/padded to ``width``."""
    inner = width - 4
    if len(text) > inner:
        text = text[: inner - 1] + "…"
    return "│ " + text.ljust(inner) + " │"


def _bar(value: float, max_value: float, width: int = 30) -> str:
    """Render a horizontal proportion bar."""
    if max_value <= 0:
        return ""
    filled = int(round((value / max_value) * width))
    return "█" * filled + "·" * (width - filled)


def render_console_report(report: ValidationReport, width: int = 100) -> str:
    """Return the full text report as a single string.

    Parameters
    ----------
    report : ValidationReport
        Result of :py:meth:`ErrorSHAPValidationFramework.run_full_validation`.
    width : int, default 100
        Console width in characters.

    Returns
    -------
    str
        Multi-line report.
    """
    lines: List[str] = []
    lines.append(DOUBLE * width)
    lines.append("Error-Aware RF + SHAP Validation Report".center(width))
    lines.append(DOUBLE * width)
    lines.append("")

    lines.append("Executive Summary")
    lines.append(HBAR * width)
    for chunk in _wrap(report.executive_summary, width):
        lines.append(chunk)
    lines.append("")
    lines.append(
        f"Model type: {report.model_type} | Error metric: {report.error_metric} | "
        f"Clusters: {report.n_clusters} | "
        f"Total observations: {report.total_observations:,}"
    )
    if report.model_type == "classification":
        lines.append(
            f"Positives: {report.positive_class_total:,}  |  "
            f"Total FN: {report.total_false_negatives:,}  |  "
            f"Total FP: {report.total_false_positives:,}"
        )
    lines.append("")

    lines.append("Global Error-RF Feature Importances")
    lines.append(HBAR * width)
    if report.global_feature_importances_error_rf:
        max_imp = max(report.global_feature_importances_error_rf.values())
        for feat, imp in sorted(
            report.global_feature_importances_error_rf.items(),
            key=lambda kv: kv[1],
            reverse=True,
        ):
            lines.append(f"{feat:<24} {imp:7.4f}  {_bar(imp, max_imp, 40)}")
    lines.append("")

    lines.append("Importance Mismatches (error RF vs primary reliance)")
    lines.append(HBAR * width)
    if report.global_importance_mismatches:
        for feat, m in sorted(
            report.global_importance_mismatches.items(),
            key=lambda kv: kv[1],
            reverse=True,
        ):
            tag = "UNDER-WEIGHTED" if m > 0 else "OVER-WEIGHTED"
            lines.append(f"{feat:<24} {m:+7.4f}  [{tag}]")
    else:
        lines.append("(none)")
    lines.append("")

    if report.systemic_issues:
        lines.append("Systemic Issues")
        lines.append(HBAR * width)
        for s in report.systemic_issues:
            for chunk in _wrap("- " + s, width):
                lines.append(chunk)
        lines.append("")

    lines.append("Cluster Findings (sorted by severity)")
    lines.append(DOUBLE * width)
    for f in report.findings:
        lines.extend(_render_finding(f, report.model_type, width))
        lines.append("")

    return "\n".join(lines)


def _render_finding(f: ClusterFinding, model_type: str, width: int) -> List[str]:
    """Render one finding into a list of boxed lines."""
    lines: List[str] = []
    p = f.profile
    header = (
        f"#{f.severity_rank}  Cluster {f.cluster_id}  "
        f"score={f.severity_score:.3f}  size={p.n_obs:,} "
        f"({p.pct_of_portfolio:.1f}%)"
    )
    lines.append(_box_top(width))
    lines.append(_box_line(header, width))
    lines.append(_box_mid(width))
    lines.append(
        _box_line(
            f"mean_error={p.mean_error:.4f}  median={p.median_error:.4f}  "
            f"p95={p.p95_error:.4f}  std={p.std_error:.4f}",
            width,
        )
    )
    lines.append(
        _box_line(
            f"mean_actual={p.mean_actual:.4f}  mean_pred={p.mean_predicted:.4f}  "
            f"bias={p.bias:+.4f}",
            width,
        )
    )
    if model_type == "classification":
        lines.append(
            _box_line(
                f"TP={p.true_positives}  FP={p.false_positives}  "
                f"FN={p.false_negatives}  TN={p.true_negatives}  "
                f"prec={p.precision:.3f}  rec={p.recall:.3f}",
                width,
            )
        )
        lines.append(
            _box_line(
                f"positives={p.positive_class_count:,}  "
                f"positive_rate={p.positive_class_rate:.4%}  "
                f"FN concentration={p.fn_rate_vs_portfolio:.1f}%",
                width,
            )
        )
        if p.fn_rate_vs_portfolio > 20.0:
            lines.append(
                _box_line(
                    "!! WARNING: cluster holds >20% of all "
                    "portfolio false negatives",
                    width,
                )
            )
    lines.append(_box_mid(width))
    lines.append(_box_line("Top drivers", width))
    for d in f.top_drivers[:5]:
        marker = "*" if d.is_problematic else " "
        lines.append(
            _box_line(
                f"{marker} {d.feature_name:<20} "
                f"|SHAP|={d.mean_abs_shap:7.4f}  "
                f"dir={d.shap_direction:<8}  "
                f"bias={d.bias_contribution:+5.2f}  "
                f"erf_imp={d.error_rf_importance:5.3f}  "
                f"divergence={d.class_shap_divergence:5.3f}",
                width,
            )
        )
    lines.append(_box_mid(width))
    lines.append(_box_line("Root cause", width))
    for chunk in _wrap(f.root_cause_summary, width - 4):
        lines.append(_box_line(chunk, width))
    lines.append(_box_mid(width))
    lines.append(_box_line("Recommendation", width))
    for chunk in _wrap(f.recommendation, width - 4):
        lines.append(_box_line(chunk, width))
    if f.related_clusters:
        lines.append(
            _box_line(
                "Related clusters: " f"{', '.join(str(c) for c in f.related_clusters)}",
                width,
            )
        )
    if f.stability is not None:
        rating = f.stability.get("rating", "n/a")
        agreement = f.stability.get("agreement", float("nan"))
        lines.append(
            _box_line(f"Stability: {rating}  agreement={agreement:.3f}", width)
        )
    lines.append(_box_bottom(width))
    return lines


def _wrap(text: str, width: int) -> List[str]:
    """Word-wrap ``text`` to lines of at most ``width`` characters."""
    if not text:
        return [""]
    words = text.split()
    out: List[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def print_cluster_shap_detail(
    finding: ClusterFinding,
    feature_diagnostics: Optional[List[FeatureDiagnostic]] = None,
) -> str:
    """Render a per-feature SHAP detail block for a single cluster.

    Parameters
    ----------
    finding : ClusterFinding
        Finding for the cluster of interest.
    feature_diagnostics : list of FeatureDiagnostic, optional
        Override list of diagnostics. Defaults to ``finding.top_drivers``.

    Returns
    -------
    str
        Multi-line table.
    """
    drivers = (
        feature_diagnostics if feature_diagnostics is not None else finding.top_drivers
    )
    p = finding.profile
    out: List[str] = []
    out.append(f"Cluster {p.cluster_id} — per-feature SHAP detail (n={p.n_obs:,})")
    out.append(HBAR * 110)
    out.append(
        f"{'feature':<24}{'mean_shap':>11}{'|SHAP|':>10}{'dir':>10}"
        f"{'bias':>9}{'erf_imp':>10}{'shap+':>10}{'shap-':>10}"
        f"{'divergence':>12}{'flag':>6}"
    )
    out.append(HBAR * 110)
    for d in drivers:
        flag = "  *" if d.is_problematic else ""
        out.append(
            f"{d.feature_name:<24}"
            f"{d.mean_shap:>11.4f}"
            f"{d.mean_abs_shap:>10.4f}"
            f"{d.shap_direction:>10}"
            f"{d.bias_contribution:>+9.2f}"
            f"{d.error_rf_importance:>10.4f}"
            f"{d.shap_mean_positive_class:>+10.4f}"
            f"{d.shap_mean_negative_class:>+10.4f}"
            f"{d.class_shap_divergence:>12.4f}"
            f"{flag:>6}"
        )
    return "\n".join(out)


def export_findings_to_pandas(report: ValidationReport) -> pd.DataFrame:
    """Flatten findings into a one-row-per-(cluster, feature) DataFrame.

    Parameters
    ----------
    report : ValidationReport
        Validation report to export.

    Returns
    -------
    pandas.DataFrame
        Flat table; empty when no findings.
    """
    rows: List[dict] = []
    for f in report.findings:
        p = f.profile
        for d in f.top_drivers:
            rows.append(
                {
                    "cluster_id": p.cluster_id,
                    "severity_rank": f.severity_rank,
                    "severity_score": f.severity_score,
                    "n_obs": p.n_obs,
                    "pct_of_portfolio": p.pct_of_portfolio,
                    "mean_error": p.mean_error,
                    "p95_error": p.p95_error,
                    "bias": p.bias,
                    "positive_class_count": p.positive_class_count,
                    "positive_class_rate": p.positive_class_rate,
                    "true_positives": p.true_positives,
                    "false_positives": p.false_positives,
                    "false_negatives": p.false_negatives,
                    "true_negatives": p.true_negatives,
                    "precision": p.precision,
                    "recall": p.recall,
                    "fn_concentration_pct": p.fn_rate_vs_portfolio,
                    "feature": d.feature_name,
                    "mean_shap": d.mean_shap,
                    "mean_abs_shap": d.mean_abs_shap,
                    "shap_direction": d.shap_direction,
                    "error_rf_importance": d.error_rf_importance,
                    "primary_model_reliance": d.primary_model_reliance,
                    "mismatch_score": d.mismatch_score,
                    "bias_contribution": d.bias_contribution,
                    "is_problematic": d.is_problematic,
                    "diagnosis": d.diagnosis,
                    "shap_mean_positive_class": d.shap_mean_positive_class,
                    "shap_mean_negative_class": d.shap_mean_negative_class,
                    "class_shap_divergence": d.class_shap_divergence,
                    "root_cause_summary": f.root_cause_summary,
                    "recommendation": f.recommendation,
                    "related_clusters": ",".join(str(c) for c in f.related_clusters),
                }
            )
    return pd.DataFrame(rows)
