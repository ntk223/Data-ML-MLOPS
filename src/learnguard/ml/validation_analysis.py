"""Week-4 (cutoff day 27) false-negative analysis and an opt-in calibrated challenger.

Reads only `validation` for evaluation (and `train` to fit the challenger).
Holdout is never loaded. The champion artifacts are read-only and no challenger
model is persisted, so nothing here can be promoted or served.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from learnguard.data.features import KEYS
from learnguard.data.loading import load_snapshot_partitions
from learnguard.ml.evaluation import (
    binary_metrics,
    calibration_bins,
    select_alert_budget_threshold,
    workload_curve,
)
from learnguard.ml.model_interface import load_scoring_model
from learnguard.ml.preprocessing import _prepare_split, _validate_run_id
from learnguard.ml.scoring import (
    STATS_FEATURE_COLUMNS,
    _ledger_cutoff_day,
    _pseudonymous_key,
)

ANALYSIS_SCHEMA_VERSION = "week4-validation-analysis.v1"
ANALYSIS_DIRNAME = "validation-analysis"
ANALYSIS_FILENAME = "week4_analysis.json"
CUTOFF_DAY = 27
SEED = 42
CALIBRATION_FOLDS = 5
PERMUTATION_REPEATS = 5
SEGMENT_COLUMNS = (
    "final_result", "insufficient_data", "code_module", "gender", "age_band",
    "disability", "imd_band", "highest_education",
)
COMPARED_METRICS = ("roc_auc", "pr_auc", "brier_score", "ece")


def false_negative_analysis(
    frame: pd.DataFrame, y_true: np.ndarray, scores: np.ndarray, threshold: float,
) -> dict[str, object]:
    """Describe at-risk students scored below `threshold` against those caught."""
    positive = y_true == 1
    missed = positive & (scores < threshold)
    caught = positive & ~missed
    positives = int(positive.sum())
    segments: dict[str, list[dict[str, object]]] = {}
    for column in SEGMENT_COLUMNS:
        if column not in frame:
            continue
        values = frame[column].astype("string").fillna("__MISSING__")
        rows = []
        for group in sorted(values.unique()):
            mask = values.eq(group).to_numpy()
            group_positives = int((mask & positive).sum())
            group_missed = int((mask & missed).sum())
            rows.append({
                "group": str(group), "sample_count": int(mask.sum()),
                "positive_count": group_positives, "false_negative_count": group_missed,
                "false_negative_rate": (
                    group_missed / group_positives if group_positives else None
                ),
            })
        segments[column] = rows
    return {
        "threshold": float(threshold),
        "positive_count": positives,
        "false_negative_count": int(missed.sum()),
        "false_negative_rate": int(missed.sum()) / positives if positives else None,
        "median_score": _median(pd.Series(scores[missed])),
        "feature_medians": {
            column: {
                "false_negative": _median(frame.loc[missed, column]),
                "true_positive": _median(frame.loc[caught, column]),
            }
            for column in STATS_FEATURE_COLUMNS if column in frame
        },
        "segments": segments,
    }


def run_validation_analysis(
    model_artifact_dir: Path | str, preprocessing_artifact_dir: Path | str,
    snapshot_path: Path | str, artifacts_dir: Path | str, run_id: str,
    *, with_challenger: bool = False,
) -> Path:
    """Publish `<artifacts>/validation-analysis/<run-id>/week4_analysis.json`."""
    run_id = _validate_run_id(run_id)
    snapshot_path = Path(snapshot_path)
    if _ledger_cutoff_day(snapshot_path) != CUTOFF_DAY:
        raise ValueError("validation_analysis_requires_day_27")
    root = Path(artifacts_dir) / ANALYSIS_DIRNAME
    target = root / run_id
    if target.exists():
        raise FileExistsError(f"validation_analysis_run_id_exists:{run_id}")

    model = load_scoring_model(model_artifact_dir, snapshot_path, preprocessing_artifact_dir)
    partitions = load_snapshot_partitions(snapshot_path, ("validation",))
    raw = partitions.frame("validation").sort_values(list(KEYS), kind="mergesort")
    prepared = _prepare_split("validation", raw)
    frame = prepared.X.copy()
    frame["code_module"] = prepared.keys["code_module"].to_numpy()
    if "final_result" in raw:
        frame["final_result"] = raw["final_result"].to_numpy()
    y_true = prepared.y.to_numpy(dtype=np.int64)
    scores = np.asarray(model.predict_positive_proba(prepared.X), dtype=np.float64)
    keys = prepared.keys.copy()
    keys["student_key"] = [
        _pseudonymous_key(str(module), str(presentation), student)
        for module, presentation, student in zip(
            keys["code_module"], keys["code_presentation"], keys["id_student"], strict=True,
        )
    ]

    champion = _evaluate(y_true, scores, keys)
    champion["model_version"] = str(model.version)
    report: dict[str, object] = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "split": "validation",
        "cutoff_day": CUTOFF_DAY,
        "snapshot_version": partitions.snapshot_version,
        "champion": champion,
        "false_negatives": _both_policies(frame, y_true, scores, keys),
        "challenger": None,
    }
    if with_challenger:
        report["challenger"] = _challenger(
            model, snapshot_path, prepared.X, frame, y_true, keys, champion,
        )

    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".{run_id}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        (staging / ANALYSIS_FILENAME).write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target / ANALYSIS_FILENAME


def _challenger(
    model, snapshot_path: Path, validation_x: pd.DataFrame, frame: pd.DataFrame,
    y_true: np.ndarray, keys: pd.DataFrame, champion: dict[str, Any],
) -> dict[str, object]:
    """Fit on train only; calibrate by cross-validation inside train."""
    train = load_snapshot_partitions(snapshot_path, ("train",))
    prepared = _prepare_split("train", train.frame("train"))
    matrix = model.transform(prepared.X)
    validation_matrix = model.transform(validation_x)
    with threadpool_limits(limits=1):
        estimator = CalibratedClassifierCV(
            HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
            method="sigmoid",
            cv=StratifiedKFold(CALIBRATION_FOLDS, shuffle=True, random_state=SEED),
        ).fit(matrix, prepared.y.to_numpy(dtype=np.int64))
        scores = np.asarray(
            estimator.predict_proba(validation_matrix)[:, 1], dtype=np.float64,
        )
        importance = permutation_importance(
            estimator, validation_matrix, y_true, scoring="roc_auc",
            n_repeats=PERMUTATION_REPEATS, random_state=SEED,
        )
    result = _evaluate(y_true, scores, keys)
    names = [str(name) for name in model.feature_names]
    ranked = sorted(
        zip(names, importance.importances_mean, importance.importances_std, strict=True),
        key=lambda item: (-item[1], item[0]),
    )
    return {
        **result,
        "model_type": "CalibratedClassifierCV(HistGradientBoostingClassifier)",
        "params": {
            "random_state": SEED, "early_stopping": False,
            "calibration_method": "sigmoid", "calibration_folds": CALIBRATION_FOLDS,
            "permutation_repeats": PERMUTATION_REPEATS,
        },
        "train_row_count": len(prepared.X),
        "delta_vs_champion": {
            name: result["metrics"][name] - champion["metrics"][name]
            for name in COMPARED_METRICS
        },
        "false_negatives": _both_policies(frame, y_true, scores, keys),
        "permutation_importance": [
            {"feature": name, "roc_auc_drop_mean": float(mean), "roc_auc_drop_std": float(std)}
            for name, mean, std in ranked[:10]
        ],
        "promotion_eligible": False,
    }


def _evaluate(y_true: np.ndarray, scores: np.ndarray, keys: pd.DataFrame) -> dict[str, Any]:
    metrics = binary_metrics(y_true, scores, keys, 0.5)
    return {
        "metrics": {
            name: metrics[name] for name in ("sample_count", "positive_count", *COMPARED_METRICS)
        },
        "workload_curve": workload_curve(y_true, scores, keys),
        "calibration_bins": calibration_bins(y_true, scores),
    }


def _both_policies(
    frame: pd.DataFrame, y_true: np.ndarray, scores: np.ndarray, keys: pd.DataFrame,
) -> dict[str, object]:
    budget = select_alert_budget_threshold(scores, keys)
    return {
        "threshold_0_5": false_negative_analysis(frame, y_true, scores, 0.5),
        "top20_budget": false_negative_analysis(frame, y_true, scores, budget.threshold),
    }


def _median(values: pd.Series) -> float | None:
    present = values.dropna()
    return float(present.median()) if len(present) else None
