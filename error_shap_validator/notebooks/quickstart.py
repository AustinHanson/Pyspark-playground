# Databricks notebook source
# MAGIC %md
# MAGIC # Error-Aware RF + SHAP Validator — Quickstart
# MAGIC
# MAGIC Generates a synthetic regression dataset, runs the seven-stage validation
# MAGIC pipeline, and prints the full report.
# MAGIC
# MAGIC ```
# MAGIC %pip install error_shap_validator shap>=0.41
# MAGIC ```

# COMMAND ----------

# MAGIC %md ## 1. Synthetic dataset
# MAGIC
# MAGIC We construct a small regression dataset with a deliberate error pocket:
# MAGIC the primary "model" under-predicts when ``f4 > 1`` and over-predicts
# MAGIC when ``f5 < -1``. The validator should isolate those zones.

# COMMAND ----------

import numpy as np
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

rng = np.random.default_rng(42)
n = 5000
f1, f2, f3, f4, f5 = (rng.normal(0, 1, n) for _ in range(5))
label = 0.5 * f1 + 0.3 * f2 + 0.1 * f3 + rng.normal(0, 0.2, n)
pred = label.copy()
pred[f4 > 1.0] -= 0.8
pred[f5 < -1.0] += 0.7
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
df = spark.createDataFrame(rows, ["f1", "f2", "f3", "f4", "f5", "label", "prediction"])
df.show(5)

# COMMAND ----------

# MAGIC %md ## 2. Run the framework

# COMMAND ----------

from error_shap_validator import ErrorSHAPValidationFramework

fw = ErrorSHAPValidationFramework(
    model_type="regression",
    error_metric="absolute_residual",
    n_clusters=5,
    n_trees=100,
    max_depth=6,
    shap_strategy="auto",  # picks native_shap if installed, else distributed_udf
)

report = fw.run_full_validation(
    df,
    feature_cols=["f1", "f2", "f3", "f4", "f5"],
    label_col="label",
    prediction_col="prediction",
)

# COMMAND ----------

# MAGIC %md ## 3. Console report

# COMMAND ----------

fw.generate_validation_report()

# COMMAND ----------

# MAGIC %md ## 4. Drill into the top-ranked cluster

# COMMAND ----------

top_cluster = report.findings[0].cluster_id
fw.print_cluster_shap_detail(top_cluster)

# COMMAND ----------

# MAGIC %md ## 5. Export findings to pandas / Delta

# COMMAND ----------

pdf = fw.export_findings_to_pandas()
display(pdf)
