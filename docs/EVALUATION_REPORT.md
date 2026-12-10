# Model evaluation report (`model-evaluation-report.v1`)

The input for `GET /model-card`. `learnguard evaluate ml` (and `all`) publishes
it next to the scorecard:

```text
<artifacts-dir>/evaluations/<run-id>/model_evaluation_report.json
```

The file is listed under `reports` in that run's manifest. The backend reads it
from the path in its `MONITORING_EVALUATION_REPORT` setting. No report is written
when the ML gate has no scored model.

It holds no student identifiers and no file paths. All numbers come from the
validation split. A value that cannot be computed is `null`, never 0.

| field | meaning |
|---|---|
| `schema_version` | `model-evaluation-report.v1` |
| `run_id`, `generated_at` | evaluation run and its time |
| `split` | `validation` |
| `model_version`, `model_type`, `snapshot_version` | what was evaluated |
| `sample_count`, `positive_count` | rows and adverse outcomes |
| `metrics` | `roc_auc`, `pr_auc`, `brier_score`, `ece`, `ece_bins` |
| `calibration_bins[]` | `lower`, `upper`, `count`, `mean_score`, `observed_rate` |
| `workload_curve[]` | at 10, 20 and 30%: `k_percent`, `alerted_count`, `precision`, `recall`, `false_positive_rate` |
| `fairness.warn_threshold`, `fairness.max_fnr_gap` | warning level and largest comparable gap |
| `fairness.policies.<threshold_0_5\|top20_budget>` | `threshold` and `dimensions[]` |
| `...dimensions[]` | `name` (the six NFR-ML4 dimensions gender, code_module, age_band, disability, imd_band, highest_education, then region and code_presentation; only columns present in the snapshot), `max_fnr_gap`, `groups[]` |
| `...groups[]` | `group`, `sample_count`, `positive_count`, `false_negative_rate`, `precision_at_top_20_pct`, `alerted_count_top_20_pct`, `small_sample` |
| `gate` | overall `status` and each check's `id` and `status` |

`max_fnr_gap` is `null` when fewer than two groups pass the small-sample guard.
