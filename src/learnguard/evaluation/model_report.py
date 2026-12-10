"""Model-card evaluation report (`model-evaluation-report.v1`).

A path-free, identifier-free summary of the ML gate, published next to
`eval_ml.json` so the backend can serve GET /model-card. Field reference:
docs/EVALUATION_REPORT.md.
"""

from __future__ import annotations

from typing import Any

REPORT_SCHEMA_VERSION = "model-evaluation-report.v1"
REPORT_FILENAME = "model_evaluation_report.json"

_GROUP_FIELDS = (
    "group", "sample_count", "positive_count", "false_negative_rate",
    "precision_at_top_20_pct", "alerted_count_top_20_pct", "small_sample",
)


def build_model_evaluation_report(scorecard: dict[str, Any]) -> dict[str, Any] | None:
    """Return the report, or None when the card has no scored ML model."""
    if scorecard.get("subject") != "ml":
        return None
    checks = {check["id"]: check for check in scorecard["checks"]}
    validation = checks.get("validation_metrics", {}).get("observed", {})
    if "metrics" not in validation:
        return None
    metrics = validation["metrics"]
    budget = checks.get("alert_budget", {}).get("observed", {})
    statuses = [check["status"] for check in checks.values()]
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_id": scorecard["run_id"],
        "generated_at": scorecard["created_at"],
        "split": "validation",
        "model_version": validation.get("model_version"),
        "model_type": validation.get("model_type"),
        "snapshot_version": validation.get("snapshot_version"),
        "sample_count": metrics["sample_count"],
        "positive_count": metrics["positive_count"],
        "metrics": {
            name: metrics[name]
            for name in ("roc_auc", "pr_auc", "brier_score", "ece", "ece_bins")
        },
        "calibration_bins": validation.get("calibration_bins"),
        "workload_curve": budget.get("workload_curve"),
        "fairness": _fairness(checks.get("fairness_slices", {}).get("observed", {})),
        "gate": {
            "status": next(
                (s for s in ("fail", "warn", "skipped") if s in statuses), "pass",
            ),
            "checks": [
                {"id": check["id"], "status": check["status"]}
                for check in scorecard["checks"]
            ],
        },
    }


def _fairness(observed: dict[str, Any]) -> dict[str, Any] | None:
    if "policies" not in observed:
        return None
    policies: dict[str, Any] = {}
    for name, policy in observed["policies"].items():
        dimensions = []
        for column in observed["columns"]:
            rows = [row for row in policy["groups"] if row["slice"] == column]
            comparable = [
                row["false_negative_rate"] for row in rows if not row["small_sample"]
            ]
            dimensions.append({
                "name": column,
                # A gap needs at least two groups that pass the sample guard.
                "max_fnr_gap": (
                    max(comparable) - min(comparable) if len(comparable) > 1 else None
                ),
                "groups": [{key: row[key] for key in _GROUP_FIELDS} for row in rows],
            })
        policies[name] = {"threshold": policy["threshold"], "dimensions": dimensions}
    gaps = [
        item["max_fnr_gap"]
        for policy in policies.values() for item in policy["dimensions"]
        if item["max_fnr_gap"] is not None
    ]
    return {
        "warn_threshold": observed["warn_threshold"],
        "max_fnr_gap": max(gaps) if gaps else None,
        "policies": policies,
    }
