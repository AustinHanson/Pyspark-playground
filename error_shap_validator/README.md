# error_shap_validator

A PySpark / Databricks-native model validation framework that combines an
Error-Aware Random Forest with full-population SHAP analysis to identify,
diagnose, and recommend remediation for primary-model failure modes.

It is **fraud-safe by default**: extreme class imbalance is preserved
end-to-end, and no surrogate model ever stands between SHAP and the actual
trained Random Forest.

---

## Install

```bash
pip install error_shap_validator
```

On Databricks, install SHAP into the cluster as well so the
highest-fidelity backend can be selected automatically:

```python
%pip install error_shap_validator shap>=0.41
```

For fully-distributed SHAP at large scale, install the SynapseML extra:

```bash
pip install error_shap_validator[synapse]
```

## Quickstart

```python
from error_shap_validator import ErrorSHAPValidationFramework

fw = ErrorSHAPValidationFramework(
    model_type="classification",
    error_metric="probability_error",
    n_clusters=5,
    shap_strategy="auto",
)
report = fw.run_full_validation(
    df,
    feature_cols=["f1", "f2", "f3", "f4", "f5"],
    label_col="label",
    prediction_col="prediction",
)
fw.generate_validation_report()
fw.print_cluster_shap_detail(report.findings[0].cluster_id)
pdf = fw.export_findings_to_pandas()
```

## Architecture

```
   ┌──────────────────────────────────────────────────────────────────────┐
   │ 1. Error target          |label - pred|, log-loss, prob_error, etc. │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 2. Error-predicting RF   Spark MLlib RF on features → error target  │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 3. Leaf-vector clustering   per-tree leaf values → KMeans clusters  │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 4. SHAP (FULL population)   distributed pandas_udf / SynapseML      │
   │                             baseline = small bg sample (~400 rows)  │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 5. Cluster profiles      n_obs, error stats, TP/FP/FN/TN, FN concn  │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 6. Feature diagnostics   per-cluster SHAP stats + class divergence  │
   │    Cross-cluster cosine similarity → related-cluster grouping       │
   ├──────────────────────────────────────────────────────────────────────┤
   │ 7. Severity + recommendations    FN-weighted ranking, root cause    │
   └──────────────────────────────────────────────────────────────────────┘
```

## Why no sampling

Fraud models operate at 0.1–2% positive rates. Sampling a cluster of 50,000
transactions with 200 frauds down to 2,000 rows retains roughly 8 fraud
cases. You cannot compute meaningful SHAP profiles on 8 positives, and the
clusters that matter most — false negatives where the model missed actual
fraud — contain the rarest observations in the rarest class. Sampling
drops those first. A validation that samples away the tail gives the model
a clean bill of health precisely where it is most dangerous.

The framework therefore **never samples the explained population**. SHAP
is computed for every observation, all aggregations run as Spark
``groupBy`` operations, and the only sampling permitted anywhere in the
pipeline is the small background reference set (~300–500 rows) used as
the SHAP baseline.

## Why no scikit-learn surrogate

Earlier approaches trained a local scikit-learn RF on a sampled subset as
a SHAP-compatible proxy for the production Spark MLlib RF. This
introduces a fidelity gap: you are explaining an approximation of the
model, not the model itself. A reviewer will rightly challenge whether a
finding on the surrogate transfers to the actual model.

``shap >= 0.41`` supports tree models directly via ``TreeExplainer``, and
SynapseML provides fully-distributed SHAP for Spark MLlib. Both eliminate
the surrogate. When neither dependency is available, the bundled
``distributed_udf`` backend computes interventional marginal-contribution
SHAP using broadcast tree dictionaries — still against the actual model,
no surrogate.

## Error metric selection

| Metric              | Model type     | Best when                                           |
|---------------------|----------------|-----------------------------------------------------|
| `absolute_residual` | regression     | Interpretable, robust, default for regression       |
| `squared_residual`  | regression     | Penalises large errors more strongly                |
| `misclassification` | classification | Error rate ≥ 0.5–1%; rare-event models will starve  |
| `probability_error` | classification | Default for classification — continuous, fraud-safe |
| `logloss`           | classification | Calibration validation, probabilistic models        |

When using `misclassification` on rare-event data the framework raises a
`ValueError` with a recommendation to switch to `probability_error`.

## Interpretation guide

* **Severity score** is a weighted combination of error ratio, cluster
  size, bias severity, tail ratio, and (for classification) FN
  concentration. The FN term carries the largest weight because a small
  cluster holding the bulk of missed fraud is the single most dangerous
  failure mode.
* **Mismatch score** = error-RF importance − primary-model reliance,
  normalised. Positive values mean the error model leans on a feature
  more than the primary model does — usually a sign the feature is
  under-weighted.
* **Class-conditional SHAP divergence** flags features whose mean SHAP
  differs materially between actual-positive and actual-negative
  observations inside the same cluster. This often diagnoses feature
  encodings that the primary model collapses.
* **Related clusters** share root-cause SHAP signatures (cosine
  similarity ≥ 0.7). When several clusters are related, a single
  specification change can resolve multiple zones at once.
* **Stability rating**: HIGH (>0.80 mean agreement), MODERATE (>0.60),
  LOW. Use `stratify_col=label_col` to keep the class ratio constant in
  every bootstrap iteration when working with imbalanced data.

## Limitations

* **Leaf-vector proxy.** The clustering step uses per-tree predicted leaf
  values rather than a proximity matrix. The proxy is faithful for
  bounded-depth trees with many distinct leaf values; for binary
  classifier trees with two distinct leaf values it is weaker, so prefer
  `probability_error` over `misclassification` when clustering classifier
  errors.
* **Background-sample sensitivity.** SHAP values depend on the reference
  distribution. The default 400-row background sample is robust for most
  applications; raise it for highly multimodal feature distributions.
* **Bootstrap stability caveats.** With n_iterations < 5 results are
  indicative only. Stratify by label for any imbalanced workload.
* **Compute cost at extreme scale.** Full-population SHAP scales linearly
  with rows × features × trees. Beyond ~100M rows, partition the
  computation by time bucket or cluster and union the results.

## Module map

| Module               | Responsibility                                       |
|----------------------|------------------------------------------------------|
| `framework.py`       | Top-level orchestrator                               |
| `error_targets.py`   | Build the error target column                        |
| `error_rf.py`        | Train the secondary error-predicting RF              |
| `leaf_clustering.py` | Per-tree leaf vectors + KMeans/BisectingKMeans       |
| `shap_strategy.py`   | Backend selection + distributed SHAP                 |
| `shap_aggregation.py`| Per-cluster SHAP statistics via Spark `groupBy`      |
| `diagnostics.py`     | Profiles, feature diagnostics, cross-cluster sim     |
| `severity.py`        | Scoring, recommendation, executive summary           |
| `stability.py`       | Bootstrap stability with stratified sampling         |
| `temporal.py`        | Time-bucketed drift, GROWING/SHRINKING/STABLE        |
| `reporting.py`       | Console + pandas export                              |
| `models.py`          | Dataclasses for findings and reports                 |

## Code style

The package targets Black (line length 88) and Ruff for linting; the
public source uses NumPy-style docstrings throughout. Run them with:

```bash
pip install -e .[dev]
black src tests
ruff check src tests
```

## Running the tests

```bash
pip install -e .[dev]
pytest tests
```

The full suite spins up a local SparkSession (`local[2]`) and runs in
well under a minute on a laptop.

## License

Apache-2.0
