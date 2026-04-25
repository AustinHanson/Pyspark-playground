"""error_diagnosis — seven-layer ML error diagnosis pipeline.

Typical usage
-------------
>>> from error_diagnosis import ErrorDiagnosisPipeline, generate_validation_report
>>>
>>> pipeline = ErrorDiagnosisPipeline(
...     feature_cols=["f1", "f2", "f3"],
...     label_col="label",
...     prediction_col="prediction",
...     probability_col="probability",   # optional
...     task_type="classification",
...     primary_model=my_fitted_rf,      # optional — enables dual SHAP
...     n_clusters=8,
... )
>>>
>>> report = pipeline.fit_transform(spark_df)   # or pandas DataFrame
>>> generate_validation_report(report)

Programmatic access
-------------------
>>> for finding in report.cluster_findings:
...     print(finding.cluster_id, finding.severity_score, finding.bias_direction)
>>>
>>> for fd in report.feature_diagnostics:
...     if fd.is_problematic:
...         print(fd.feature_name, fd.problematic_reason)
"""

from .models import ClusterFinding, FeatureDiagnostic, ValidationReport
from .pipeline import ErrorDiagnosisPipeline
from .report import generate_validation_report, report_to_string

__all__ = [
    "ErrorDiagnosisPipeline",
    "ValidationReport",
    "ClusterFinding",
    "FeatureDiagnostic",
    "generate_validation_report",
    "report_to_string",
]
