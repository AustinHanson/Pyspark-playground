"""Formatted console report from a ValidationReport.

Call ``generate_validation_report(report)`` to print a structured summary
suitable for pasting into a validation document or Databricks notebook cell.
"""
from __future__ import annotations

import io
import sys
from typing import TextIO

from .models import ValidationReport

_W = 74
_SEP = "=" * _W
_SEP2 = "-" * _W


def generate_validation_report(
    report: ValidationReport,
    file: TextIO = sys.stdout,
) -> None:
    """Print a human-readable validation report to *file* (default: stdout).

    The output is designed to be copy-pasted into a validation document.
    Sections:
      1. Global header & summary
      2. Global error-RF feature importances (top 10, ASCII bar chart)
      3. Feature diagnostics (problematic features only)
      4. Cluster findings sorted by severity

    Parameters
    ----------
    report:
        A :class:`~error_diagnosis.models.ValidationReport` returned by
        :meth:`~error_diagnosis.pipeline.ErrorDiagnosisPipeline.fit_transform`.
    file:
        Writable text stream.  Pass an ``io.StringIO`` to capture the output.
    """
    lines = _render(report)
    file.write("\n".join(lines) + "\n")
    file.flush()


def report_to_string(report: ValidationReport) -> str:
    """Return the formatted report as a plain string."""
    buf = io.StringIO()
    generate_validation_report(report, file=buf)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# Internal rendering
# ─────────────────────────────────────────────────────────────────────────────

def _render(report: ValidationReport) -> list[str]:
    out: list[str] = []

    def ln(s: str = "") -> None:
        out.append(s)

    # ── Header ────────────────────────────────────────────────────────────── #
    ln(_SEP)
    ln("  ERROR DIAGNOSIS PIPELINE — VALIDATION REPORT")
    ln(_SEP)
    ln(f"  Task type         : {report.task_type}")
    ln(f"  Observations      : {report.n_observations:,}")
    ln(f"  Features          : {report.n_features}")
    ln(f"  Clusters          : {report.n_clusters}")
    ln(f"  SHAP available    : {'yes' if report.cluster_similarity_matrix is not None else 'no (pip install shap)'}")
    ln(f"  Global mean error : {report.global_mean_error:.6f}")
    ln(f"  Overall bias      : {report.overall_bias_direction}")
    ln()
    ln(f"  Summary: {report.summary}")
    ln()

    # ── Global feature importances ─────────────────────────────────────────── #
    ln(_SEP)
    ln("  GLOBAL ERROR-RF FEATURE IMPORTANCES  (top 10)")
    ln(_SEP2)
    sorted_imps = sorted(
        report.global_error_rf_importances.items(), key=lambda kv: kv[1], reverse=True
    )
    max_imp = sorted_imps[0][1] if sorted_imps else 1.0
    for fname, imp in sorted_imps[:10]:
        bar_len = int((imp / max_imp) * 38)
        bar = "#" * bar_len
        ln(f"  {fname:<32s} {imp:.4f}  {bar}")
    ln()

    # ── Problematic features ───────────────────────────────────────────────── #
    ln(_SEP)
    ln("  FEATURE DIAGNOSTICS  (problematic features flagged by Layer 6)")
    ln(_SEP2)
    prob_feats = [fd for fd in report.feature_diagnostics if fd.is_problematic]
    if prob_feats:
        for fd in sorted(prob_feats, key=lambda x: x.error_rf_importance, reverse=True):
            ln(f"  {fd.feature_name}")
            ln(f"    Error-RF importance : {fd.error_rf_importance:.4f}")
            if fd.primary_model_importance is not None:
                ln(f"    Primary reliance    : {fd.primary_model_importance:.4f}")
                ln(f"    Mismatch score      : {fd.importance_mismatch_score:+.4f}")
            ln(f"    SHAP direction      : {fd.shap_direction}")
            ln(f"    Bias contribution   : {fd.bias_contribution:+.4f}")
            if fd.problematic_reason:
                ln(f"    Reason              : {fd.problematic_reason}")
            ln()
    else:
        ln("  No features flagged as problematic.")
        ln()

    # ── All features (compact) ────────────────────────────────────────────── #
    ln(_SEP)
    ln("  ALL FEATURE DIAGNOSTICS")
    ln(_SEP2)
    ln(f"  {'Feature':<32s} {'ErrImp':>7} {'PrimRel':>8} {'Mismatch':>9} {'BiasCont':>9}  Direction")
    ln(f"  {'-'*32} {'-'*7} {'-'*8} {'-'*9} {'-'*9}  {'-'*18}")
    for fd in sorted(report.feature_diagnostics, key=lambda x: x.error_rf_importance, reverse=True):
        prim = f"{fd.primary_model_importance:8.4f}" if fd.primary_model_importance is not None else "       —"
        flag = " *" if fd.is_problematic else "  "
        ln(
            f"  {fd.feature_name:<32s} {fd.error_rf_importance:7.4f} {prim}"
            f" {fd.importance_mismatch_score:+9.4f} {fd.bias_contribution:+9.4f}"
            f"  {fd.shap_direction}{flag}"
        )
    ln()

    # ── Cluster similarity ─────────────────────────────────────────────────── #
    if report.cluster_similarity_matrix is not None:
        ln(_SEP)
        ln("  CLUSTER SHAP SIMILARITY (cosine)  — cells >= 0.75 indicate related failure modes")
        ln(_SEP2)
        sim = report.cluster_similarity_matrix
        n = sim.shape[0]
        header = "       " + "".join(f"  C{c:02d}" for c in range(n))
        ln(header)
        for i in range(n):
            row = f"  C{i:02d}  "
            for j in range(n):
                v = sim[i, j]
                row += f" {v:4.2f}" if v < 1.0 else "  1.0"
            ln(row)
        ln()

    # ── Cluster findings ───────────────────────────────────────────────────── #
    ln(_SEP)
    ln("  CLUSTER FINDINGS  (sorted by severity, highest first)")

    for finding in report.cluster_findings:
        ln(_SEP2)
        bar_len = int(finding.severity_score * 22)
        bar = "#" * bar_len
        sev_str = f"{finding.severity_score:.3f}"
        ln(f"  Cluster {finding.cluster_id:>2d}  |  severity {sev_str}  [{bar:<22s}]")
        ln(f"    Size             : {finding.size:,} obs ({finding.fraction_of_data:.1%} of data)")
        ln(f"    Mean error       : {finding.mean_error:.6f}")
        ln(f"    Median error     : {finding.median_error:.6f}")
        ln(f"    P95 error        : {finding.p95_error:.6f}")
        ln(
            f"    Bias direction   : {finding.bias_direction}"
            f"  (mean residual {finding.mean_signed_residual:+.4f})"
        )
        if finding.false_positive_rate is not None:
            ln(
                f"    FPR / FNR        : {finding.false_positive_rate:.2%}"
                f" / {finding.false_negative_rate:.2%}"
            )
        if finding.top_error_features:
            ln(f"    Top error drivers: {', '.join(finding.top_error_features)}")
        if finding.related_clusters:
            ln(f"    Related clusters : {finding.related_clusters}")
        ln()
        ln(f"    Root cause:")
        for sentence in finding.root_cause_summary.split(". "):
            sentence = sentence.strip()
            if sentence:
                ln(f"      {sentence}.")
        ln()
        ln("    Recommendations:")
        for rec in finding.recommendations:
            ln(f"      - {rec}")
        ln()

    ln(_SEP)
    ln("  END OF REPORT")
    ln(_SEP)

    return out
