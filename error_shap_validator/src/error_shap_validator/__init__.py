"""Error-Aware RF + SHAP MRM validation framework.

A PySpark/Databricks-native framework that combines Error-Aware Random Forest
clustering with full-population SHAP analysis to identify, diagnose, and
generate remediation recommendations for primary model failure modes.

Design constraints:
    * SHAP is computed against the actual Spark MLlib RF model — no sklearn
      surrogate model is ever trained.
    * No sampling of the explained population. The only sampling permitted is
      the small (300-500 row) SHAP background reference set.
    * Fraud-safe by default: extreme class imbalance is preserved end-to-end.
"""
from error_shap_validator.framework import ErrorSHAPValidationFramework
from error_shap_validator.models import (
    ClusterFinding,
    ClusterProfile,
    FeatureDiagnostic,
    ValidationReport,
)

__all__ = [
    "ErrorSHAPValidationFramework",
    "ClusterFinding",
    "ClusterProfile",
    "FeatureDiagnostic",
    "ValidationReport",
]

__version__ = "0.1.0"
