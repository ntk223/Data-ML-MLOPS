"""ML-12: week-4 false negatives and the opt-in calibrated challenger."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from learnguard.cli import main
from learnguard.ml import validation_analysis
from learnguard.ml.validation_analysis import (
    false_negative_analysis,
    run_validation_analysis,
)
from tests.test_evaluation_gates import ml_stack  # noqa: F401 — shared fixture


def test_false_negative_analysis_hand_computed():
    frame = pd.DataFrame({
        "gender": ["F", "F", "M", "M"], "n_clicks_before_cutoff": [1.0, 3.0, 5.0, 7.0],
        "insufficient_data": [False, False, False, False],
        "final_result": ["Fail", "Withdrawn", "Fail", "Pass"],
    })
    result = false_negative_analysis(
        frame, np.array([1, 1, 1, 0]), np.array([0.2, 0.9, 0.4, 0.1]), 0.5,
    )
    assert result["positive_count"] == 3
    assert result["false_negative_count"] == 2
    assert result["false_negative_rate"] == pytest.approx(2 / 3)
    assert result["feature_medians"]["n_clicks_before_cutoff"] == {
        "false_negative": 3.0, "true_positive": 3.0,
    }
    gender = {row["group"]: row for row in result["segments"]["gender"]}
    assert gender["F"]["false_negative_rate"] == 0.5
    outcome = {row["group"]: row for row in result["segments"]["final_result"]}
    assert outcome["Fail"]["false_negative_count"] == 2
    assert outcome["Pass"]["false_negative_rate"] is None


def test_default_run_analyses_champion_only_and_never_loads_holdout(
    ml_stack, tmp_path, monkeypatch,  # noqa: F811
):
    _, snapshot, pre, model = ml_stack
    loaded: list[tuple[str, ...]] = []
    original = validation_analysis.load_snapshot_partitions

    def spy(path, names):
        loaded.append(tuple(names))
        return original(path, names)

    monkeypatch.setattr(validation_analysis, "load_snapshot_partitions", spy)
    before = sorted((p.name, p.read_bytes()) for p in model.artifact_dir.iterdir())
    path = run_validation_analysis(
        model.artifact_dir, pre.artifact_dir, snapshot, tmp_path, "analysis-1",
    )
    report = json.loads(path.read_text())
    assert report["challenger"] is None
    assert report["split"] == "validation" and report["cutoff_day"] == 27
    assert set(report["false_negatives"]) == {"threshold_0_5", "top20_budget"}
    assert loaded == [("validation",)]
    assert before == sorted((p.name, p.read_bytes()) for p in model.artifact_dir.iterdir())
    with pytest.raises(FileExistsError):
        run_validation_analysis(
            model.artifact_dir, pre.artifact_dir, snapshot, tmp_path, "analysis-1",
        )


def test_opt_in_challenger_is_calibrated_reproducible_and_not_promotable(
    ml_stack, tmp_path,  # noqa: F811
):
    _, snapshot, pre, model = ml_stack
    reports = []
    for run_id in ("challenger-1", "challenger-2"):
        path = run_validation_analysis(
            model.artifact_dir, pre.artifact_dir, snapshot, tmp_path, run_id,
            with_challenger=True,
        )
        reports.append(json.loads(path.read_text()))
    challenger = reports[0]["challenger"]
    assert challenger == reports[1]["challenger"]
    assert challenger["promotion_eligible"] is False
    assert challenger["params"]["calibration_method"] == "sigmoid"
    assert challenger["params"]["random_state"] == 42
    assert {"roc_auc", "brier_score", "ece"} <= set(challenger["metrics"])
    assert challenger["delta_vs_champion"]["roc_auc"] == pytest.approx(
        challenger["metrics"]["roc_auc"] - reports[0]["champion"]["metrics"]["roc_auc"]
    )
    assert challenger["permutation_importance"]
    assert not list((tmp_path / "validation-analysis").rglob("*.joblib"))


def test_cli_analyze_validation(ml_stack, tmp_path, capsys):  # noqa: F811
    _, snapshot, pre, model = ml_stack
    code = main([
        "ml", "analyze-validation", "--snapshot", str(snapshot),
        "--model-artifact-dir", str(model.artifact_dir),
        "--preprocessing-artifact-dir", str(pre.artifact_dir),
        "--artifacts-dir", str(tmp_path), "--run-id", "cli-1",
    ])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
