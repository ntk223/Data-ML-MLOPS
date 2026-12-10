"""ML-11: six fairness dimensions, ECE, multi-K curves and the model-card report."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from learnguard.evaluation.ml_gate import run_ml_gate
from learnguard.evaluation.model_report import REPORT_FILENAME
from learnguard.evaluation.scorecard import publish_evaluation_run
from learnguard.ml.evaluation import calibration_bins, workload_curve
from tests.test_evaluation_gates import ml_stack  # noqa: F401 — shared fixture

SIX_DIMENSIONS = {
    "gender", "code_module", "age_band", "disability", "imd_band", "highest_education",
}


def _keys(count: int) -> pd.DataFrame:
    return pd.DataFrame({
        "code_module": "AAA", "code_presentation": "2014B",
        "id_student": np.arange(count),
    })


def test_workload_curve_hand_computed():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(0.95, 0.05, 10)
    curve = workload_curve(y, scores, _keys(10))
    assert [point["k_percent"] for point in curve] == [10, 20, 30]
    assert curve[0] == {
        "k_percent": 10, "alerted_count": 1, "precision": 1.0,
        "recall": pytest.approx(1 / 3), "false_positive_rate": 0.0,
    }
    assert curve[2]["precision"] == pytest.approx(2 / 3)
    assert curve[2]["false_positive_rate"] == pytest.approx(1 / 7)


def test_workload_curve_without_positives_is_not_zero():
    curve = workload_curve(np.zeros(10, dtype=int), np.linspace(0, 1, 10), _keys(10))
    assert all(point["recall"] is None for point in curve)


def test_calibration_bins_empty_bin_is_not_zero():
    bins = calibration_bins(np.array([0, 1]), np.array([0.05, 0.95]))
    assert len(bins) == 10
    assert sum(item["count"] for item in bins) == 2
    assert bins[5]["count"] == 0
    assert bins[5]["mean_score"] is None and bins[5]["observed_rate"] is None
    assert bins[9]["observed_rate"] == 1.0


def test_gate_covers_six_dimensions_and_publishes_report(ml_stack, tmp_path):  # noqa: F811
    _, snapshot, pre, model = ml_stack
    card = run_ml_gate(model.artifact_dir, pre.artifact_dir, snapshot, "report-1")
    checks = {check.id: check for check in card.checks}

    assert SIX_DIMENSIONS <= set(checks["fairness_slices"].observed["columns"])
    # Backward compatible: the previously reported columns stay.
    assert {"region", "code_presentation"} <= set(checks["fairness_slices"].observed["columns"])
    assert "ece" in checks["validation_metrics"].observed
    assert "ece=" in checks["validation_metrics"].details
    assert len(checks["alert_budget"].observed["workload_curve"]) == 3

    run_dir = publish_evaluation_run(tmp_path, "report-1", [card])
    text = (run_dir / REPORT_FILENAME).read_text()
    report = json.loads(text, parse_constant=lambda value: pytest.fail(value))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert REPORT_FILENAME in manifest["reports"]
    assert set(manifest["scorecards"]) == {"eval_ml.json"}

    assert report["schema_version"] == "model-evaluation-report.v1"
    assert report["split"] == "validation"
    assert report["model_version"] == checks["artifact_integrity"].observed["model_version"]
    assert report["snapshot_version"].startswith("snapshot-v1:")
    assert report["sample_count"] == 300
    assert set(report["metrics"]) == {"roc_auc", "pr_auc", "brier_score", "ece", "ece_bins"}
    assert [p["k_percent"] for p in report["workload_curve"]] == [10, 20, 30]
    assert len(report["calibration_bins"]) == 10
    assert report["fairness"]["warn_threshold"] == 0.10
    for policy in report["fairness"]["policies"].values():
        names = {item["name"] for item in policy["dimensions"]}
        assert SIX_DIMENSIONS <= names
        # Constant column: one group only, so there is no gap to compare.
        education = next(i for i in policy["dimensions"] if i["name"] == "highest_education")
        assert education["max_fnr_gap"] is None
        assert "precision_at_top_20_pct" in education["groups"][0]
    # No paths and no student identifiers leave the gate.
    assert str(snapshot.parent) not in text
    assert "id_student" not in text and "student_key" not in text


def test_failed_model_load_publishes_no_report(ml_stack, tmp_path):  # noqa: F811
    _, snapshot, pre, _ = ml_stack
    card = run_ml_gate(tmp_path / "absent", pre.artifact_dir, snapshot, "report-2")
    run_dir = publish_evaluation_run(tmp_path, "report-2", [card])
    assert not (run_dir / REPORT_FILENAME).exists()
