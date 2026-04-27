"""Error-Aware RF + SHAP model validation framework.

A PySpark/Databricks-native framework that combines Error-Aware Random Forest
clustering with full-population SHAP analysis to identify, diagnose, and
generate remediation recommendations for primary model failure modes.

Notes
-----
The framework is fraud-safe by construction:

* SHAP is computed against the actual Spark MLlib RF model — no scikit-learn
  surrogate model is ever trained.
* No sampling of the explained population. The only sampling permitted is
  the small (300-500 row) SHAP background reference set.
* Extreme class imbalance is preserved end-to-end.
"""

from error_shap_validator.framework import (
    ErrorSHAPValidationFramework,
    validate_model,
)
from error_shap_validator.models import (
    ClusterFinding,
    ClusterProfile,
    FeatureDiagnostic,
    ValidationReport,
)

__all__ = [
    "ClusterFinding",
    "ClusterProfile",
    "ErrorSHAPValidationFramework",
    "FeatureDiagnostic",
    "ValidationReport",
    "validate_model",
]

__version__ = "0.1.0"
