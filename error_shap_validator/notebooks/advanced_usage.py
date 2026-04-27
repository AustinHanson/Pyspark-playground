# Databricks notebook source
# MAGIC %md
# MAGIC # Error-Aware RF + SHAP Validator — Advanced Usage
# MAGIC
# MAGIC * Fraud-imbalanced classifier with full-population SHAP.
# MAGIC * Custom primary-model reliance dictionary.
# MAGIC * Stratified bootstrap stability test.
# MAGIC * Temporal drift across vintages.

# COMMAND ----------

import numpy as np
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# MAGIC %md ## 1. Fraud-imbalanced dataset (0.5% positive rate)
# MAGIC
# MAGIC We inject a localised under-prediction zone (``f1 > 0.8 AND f3 < -0.2``)
# MAGIC that becomes a concentrated false-negative pocket. The framework should
# MAGIC surface that cluster at the top of the severity ranking.

# COMMAND ----------

rng = np.random.default_rng(44)
n = 20000
f1, f2, f3, f4, f5 = (rng.normal(0, 1, n) for _ in range(5))
fraud_zone = (f1 > 0.8) & (f3 < -0.2)

base_logit = -6.0 + 0.7 * f1 + 0.5 * f2 - 0.3 * f3 + 1.6 * fraud_zone
p_true = 1.0 / (1.0 + np.exp(-base_logit))
label = (rng.uniform(0, 1, n) < p_true).astype(int)

# Primary "model" severely under-predicts inside the fraud zone.
pred = p_true.copy()
pred[fraud_zone] *= 0.15
pred = np.clip(pred + rng.normal(0, 0.005, n), 1e-4, 1 - 1e-4)

vintage = rng.integers(0, 6, n)  # 6 monthly vintages

rows = list(
    zip(
        f1.tolist(),
        f2.tolist(),
        f3.tolist(),
        f4.tolist(),
        f5.tolist(),
        label.tolist(),
        pred.tolist(),
        vintage.tolist(),
    )
)
fraud_df = spark.createDataFrame(
    rows, ["f1", "f2", "f3", "f4", "f5", "label", "prediction", "month"]
)
print("Positive rate:", label.mean())

# COMMAND ----------

# MAGIC %md ## 2. Run framework with custom primary reliance

# COMMAND ----------

from error_shap_validator import ErrorSHAPValidationFramework

# Suppose the primary model is a logistic regression and we have its coefficients.
primary_reliance = {"f1": 0.7, "f2": 0.5, "f3": 0.3, "f4": 0.0, "f5": 0.0}

fw = ErrorSHAPValidationFramework(
    model_type="classification",
    error_metric="probability_error",
    n_clusters=5,
    n_trees=150,
    max_depth=6,
    shap_strategy="auto",
)

report = fw.run_full_validation(
    fraud_df,
    feature_cols=["f1", "f2", "f3", "f4", "f5"],
    label_col="label",
    prediction_col="prediction",
    time_col="month",
    primary_reliance=primary_reliance,
)

fw.generate_validation_report()

# COMMAND ----------

# MAGIC %md ## 3. Inspect the FN-concentrated cluster

# COMMAND ----------

worst = max(report.findings, key=lambda f: f.profile.fn_rate_vs_portfolio)
print(
    f"Worst FN concentration: cluster {worst.cluster_id} "
    f"holds {worst.profile.fn_rate_vs_portfolio:.1f}% of all portfolio FNs."
)

fw.print_cluster_shap_detail(worst.cluster_id)

# COMMAND ----------

# MAGIC %md ## 4. Stratified bootstrap stability
# MAGIC
# MAGIC Without stratification a 0.5% positive rate produces bootstrap iterations
# MAGIC that randomly drop fraud cases out of clusters entirely. Passing
# MAGIC ``stratify_col=label_col`` re-samples positives and negatives
# MAGIC independently so the class ratio is preserved every iteration.

# COMMAND ----------

stability = fw.run_stability_test(
    fraud_df,
    feature_cols=["f1", "f2", "f3", "f4", "f5"],
    label_col="label",
    prediction_col="prediction",
    n_iterations=3,
    sample_fraction=0.7,
    stratify_col="label",
)
print(f"Stability rating: {stability.rating}  agreement={stability.mean_agreement:.3f}")

# COMMAND ----------

# MAGIC %md ## 5. Temporal drift

# COMMAND ----------

from error_shap_validator.temporal import temporal_breakdown, temporal_drift

enriched = fw.get_enriched_dataframe()
slices = temporal_breakdown(enriched, time_col="month")
drift = temporal_drift(enriched, time_col="month")

for d in drift:
    print(
        f"Cluster {d.cluster_id}: early {d.early_share:.2%} -> "
        f"late {d.late_share:.2%}  [{d.drift_label}]"
    )

# COMMAND ----------

# MAGIC %md ## 6. Export to pandas for downstream dashboards

# COMMAND ----------

pdf = fw.export_findings_to_pandas()
display(pdf.sort_values("severity_score", ascending=False))
