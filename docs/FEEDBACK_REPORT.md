# Offline report on advisor feedback and final results

Implements item 5 of the feedback-loop requirements. The report is evaluation only: it holds aggregates per `model_version`, no student rows, and never produces training labels.

```bash
python -m learnguard.evaluation.feedback_report --input feedback-ml-export.json --output report.json
```

## Input: the backend export

The JSON body of `GET /feedback/ml-export` (admin), with `schema_version` = `feedback-ml-export.v1` and four lists. Every record has `code_module`, `code_presentation`, `student_key` (pseudonymous key), `prediction_run_id`, `model_version`, `risk_score` (number or null) and `threshold` (number or null).

| List | Additional fields | Used for |
|---|---|---|
| `assessments` | `verdict` (`agree`, `disagree`), `reason_code` (`not_at_risk`, `valid_circumstance`, `data_incomplete`, `already_supported`, `other` or null; only with `disagree`), `created_at` | agreement rate, disagreement reasons |
| `deferrals` | `prediction_status`, `reason_code`, `created_at` | counts by reason |
| `manual_flags` | `prediction_status`, `created_at` | missed cases |
| `outcomes` | `prediction_status`, `final_result` (`Pass`, `Distinction`, `Fail`, `Withdrawn`), `source`, `simulated`, `contacted`; one record per student | right or wrong against the final result |

A record with a missing or extra field is refused, so advisor names and free text cannot reach ML through new fields.

## Output, per `model_version`

The top-level JSON object has `schema_version` (`feedback-report.v1`),
`min_group_size`, `notes`, and `models`. Each model has the fields below;
all three deferral reason keys are present even when their counts are zero.

- `agreement`: agree and disagree counts and `agree_rate`. The backend sends each advisor's latest opinion per prediction run.
- `disagreement_reasons`: by `reason_code` (`unspecified` when empty).
- `deferrals`: `total` and `by_reason` counts for `overloaded`, `already_supported`, and `not_needed`.
- `outcomes.contacted` and `outcomes.not_contacted`: TP, FP, FN, TN, `accuracy`, `precision`, `recall`. Predicted at risk means `risk_score >= threshold`; `insufficient_data` or a missing score or threshold counts as `without_prediction`. An at-risk result is `Fail` or `Withdrawn`.
- `simulated_final_results`: how many final results are simulated.
- `missed_cases`: students an advisor added by hand (each counted once) and how many ended at risk.

A rate is `null` when its denominator is under 10; counts are always shown.

## Reading the result

- Assessments and manual flags exist only for students advisors saw (selection bias).
- Contacted students: the intervention can change the result, so a pass does not show the model was wrong.
- The prediction in `outcomes` is the one stored at the first outcome import and can differ from the one the advisor saw. `contacted` means the student was reached at least once.
- Final results replayed from OULAD are a simulation.
