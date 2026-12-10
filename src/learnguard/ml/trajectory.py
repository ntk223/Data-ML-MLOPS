"""F5 — risk trajectory at the end of weeks 2, 4, 6 and 8.

One logistic model per cutoff, built by the same snapshot, leakage audit,
preprocessing and training steps as the day-27 pipeline, so nothing after a
cutoff reaches that cutoff. Students already withdrawn at a cutoff are not in
its cohort. The day-27 predictions and queue are never touched: pass the
published day-27 batch to copy its scores into the day-27 point.

Rows go to `ml_risk_trajectory`. The backend repo owns the migration; this job
creates the table only when it is missing and otherwise just upserts.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, create_engine, text

from learnguard.data.features import SPLIT_RULES, build_feature_snapshot
from learnguard.data.leakage import audit_snapshot
from learnguard.data.loading import load_snapshot_partitions
from learnguard.ml.evaluation import binary_metrics, select_alert_budget_threshold
from learnguard.ml.model_interface import load_scoring_model
from learnguard.ml.predictions_store import TABLE_NAME_PATTERN, _sqlalchemy_dsn
from learnguard.ml.preprocessing import (
    _prepare_split,
    _validate_run_id,
    build_preprocessing_artifact,
)
from learnguard.ml.scoring import BatchScorer, PredictionStatus, _pseudonymous_key
from learnguard.ml.training import train_logistic_baseline
from learnguard.settings import CUTOFF_DAY

# Day n of week w is 7w - 1 (day 0 opens week 1), as CUTOFF_DAY = 27 for week 4.
TRAJECTORY_CUTOFF_DAYS: tuple[int, ...] = (13, 27, 41, 55)
TRAJECTORY_TABLE = "ml_risk_trajectory"
TRAJECTORY_REPORT_SCHEMA_VERSION = "trajectory-report.v1"
TRAJECTORY_COLUMNS: tuple[str, ...] = (
    "code_module", "code_presentation", "student_key", "cutoff_day",
    "risk_score", "threshold", "status", "model_version",
)
_KEY_COLUMNS = ("code_module", "code_presentation", "student_key", "cutoff_day")
# Same policy as releases: holdout is never scored for serving.
_ALLOWED_SPLITS = ("train", "validation")
_ALERT_BUDGET = 0.20
_MODEL_VERSION_LIMIT = 128
_REPORT_METRICS = (
    "sample_count", "positive_count", "roc_auc", "pr_auc", "brier_score", "ece",
    "precision_at_top_20_pct", "recall_at_top_20_pct",
)


@dataclass(frozen=True)
class TrajectoryResult:
    status: str
    run_dir: Path
    rows_path: Path
    report_path: Path
    row_count: int
    database_write: str = "skipped_no_dsn"
    database_rows: int | None = None


def run_trajectory(processed_dir: Path | str, artifacts_dir: Path | str, run_id: str, *,
                   splits: Sequence[str] = _ALLOWED_SPLITS,
                   cutoff_days: Sequence[int] = TRAJECTORY_CUTOFF_DAYS,
                   day27_predictions: Path | str | None = None) -> TrajectoryResult:
    """Train and score every cutoff; publish rows plus a per-cutoff report."""
    run_id = _validate_run_id(run_id)
    processed = Path(processed_dir)
    splits = tuple(dict.fromkeys(splits))
    if not splits or any(name not in _ALLOWED_SPLITS for name in splits):
        raise ValueError("trajectory_split_forbidden")
    if not cutoff_days or any(day not in TRAJECTORY_CUTOFF_DAYS for day in cutoff_days):
        raise ValueError("trajectory_cutoff_day_invalid")
    published = (
        None if day27_predictions is None
        else _published_day27_rows(Path(day27_predictions), splits)
    )
    run_dir = Path(artifacts_dir) / "trajectory-runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"trajectory_run_id_exists:{run_id}")
    run_dir.mkdir(parents=True)

    frames: list[pd.DataFrame] = []
    entries: list[dict[str, object]] = []
    for day in sorted(set(cutoff_days)):
        if day == CUTOFF_DAY and published is not None:
            rows = published
            entry: dict[str, object] = {
                "cutoff_day": day, "week": (day + 1) // 7, "source": "published_predictions",
                "leakage_audit": None, "snapshot_version": None, "metrics": None,
                "excluded_withdrawn_by_cutoff": None,
                "model_version": str(rows["model_version"].iloc[0]),
                "threshold": float(rows["threshold"].iloc[0]),
            }
        else:
            rows, entry = _score_cutoff(processed, run_dir, run_id, day, splits)
        entry["rows"] = len(rows)
        entry["status_counts"] = {
            str(key): int(value) for key, value in rows["status"].value_counts().items()
        }
        frames.append(rows)
        entries.append(entry)

    frame = pd.concat(frames, ignore_index=True).sort_values(
        ["cutoff_day", "code_module", "code_presentation", "student_key"], kind="mergesort",
    ).reset_index(drop=True)
    _validate_rows(frame)
    rows_path = run_dir / "trajectory.parquet"
    frame.to_parquet(rows_path, index=False)
    report_path = run_dir / "trajectory_report.json"
    report_path.write_text(json.dumps({
        "schema_version": TRAJECTORY_REPORT_SCHEMA_VERSION,
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "scored_splits": list(splits),
        "metrics_split": "validation",
        "alert_budget_fraction": _ALERT_BUDGET,
        "model_type": "logistic_regression",
        "cutoffs": entries,
    }, indent=2) + "\n", encoding="utf-8")
    (run_dir / "_SUCCESS").write_text("", encoding="utf-8")
    return TrajectoryResult("ok", run_dir, rows_path, report_path, len(frame))


def _score_cutoff(processed: Path, run_dir: Path, run_id: str, day: int,
                  splits: tuple[str, ...]) -> tuple[pd.DataFrame, dict[str, object]]:
    day_dir = run_dir / f"day-{day}"
    snapshot = day_dir / "snapshot.parquet"
    day_dir.mkdir()
    build_feature_snapshot(processed, snapshot, day)
    audit = audit_snapshot(snapshot, processed, day)
    if audit.status != "ok":
        raise ValueError(f"trajectory_leakage_audit_failed:day={day}")
    preprocessing = build_preprocessing_artifact(snapshot, day_dir, run_id)
    training = train_logistic_baseline(snapshot, preprocessing.artifact_dir, day_dir, run_id)
    model = load_scoring_model(training.artifact_dir, snapshot, preprocessing.artifact_dir)
    partitions = load_snapshot_partitions(snapshot, tuple(dict.fromkeys((*splits, "validation"))))

    validation = _prepare_split("validation", partitions.frame("validation"))
    validation_scores = model.predict_positive_proba(validation.X)
    threshold = select_alert_budget_threshold(
        validation_scores, _keys_with_student_key(validation.keys), _ALERT_BUDGET,
    ).threshold
    metrics = binary_metrics(
        validation.y.to_numpy(), validation_scores, validation.keys, threshold,
    )

    scorer = BatchScorer()
    parts: list[pd.DataFrame] = []
    for split in splits:
        prepared = _prepare_split(split, partitions.frame(split))
        scores = model.predict_positive_proba(prepared.X)
        insufficient = prepared.X["insufficient_data"].to_numpy(dtype=bool)
        statuses = [
            scorer.assign_review_state(
                float(score), threshold, 1.0 - abs(2.0 * float(score) - 1.0),
                "insufficient_data" if missing else "ok",
            ).value
            for score, missing in zip(scores, insufficient)
        ]
        part = _keys_with_student_key(prepared.keys).drop(columns=["id_student"])
        part["risk_score"] = scores
        part["status"] = statuses
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    rows["cutoff_day"] = day
    rows["threshold"] = threshold
    rows["model_version"] = model.version
    rows = _finalise(rows)

    registration = _read_table(processed, "studentRegistration")
    presentations = [name for name, split in SPLIT_RULES.items() if split in splits]
    scoped = registration[registration["code_presentation"].isin(presentations)]
    return rows, {
        "cutoff_day": day, "week": (day + 1) // 7, "source": "trained",
        "leakage_audit": audit.status,
        "snapshot_version": partitions.snapshot_version,
        "model_version": model.version,
        "threshold": float(threshold),
        "metrics": {name: metrics[name] for name in _REPORT_METRICS},
        "excluded_withdrawn_by_cutoff": int((scoped["date_unregistration"] <= day).sum()),
    }


def _read_table(processed: Path, name: str) -> pd.DataFrame:
    path = processed / f"{name}.parquet"
    return pd.read_parquet(path if path.is_file() else processed / "canonical" / f"{name}.parquet")


def _keys_with_student_key(keys: pd.DataFrame) -> pd.DataFrame:
    result = keys.loc[:, ["code_module", "code_presentation", "id_student"]].reset_index(drop=True)
    result["student_key"] = [
        _pseudonymous_key(module, presentation, student)
        for module, presentation, student in result.itertuples(index=False, name=None)
    ]
    return result


def _finalise(rows: pd.DataFrame) -> pd.DataFrame:
    """Contract columns; a row that is not `scored` carries no risk score."""
    result = rows.loc[:, list(TRAJECTORY_COLUMNS)].copy()
    result["code_module"] = result["code_module"].astype(str)
    result["code_presentation"] = result["code_presentation"].astype(str)
    result["risk_score"] = result["risk_score"].astype("float64").where(
        result["status"] == PredictionStatus.SCORED.value, np.nan,
    )
    result["cutoff_day"] = result["cutoff_day"].astype("int64")
    return result


def _published_day27_rows(path: Path, splits: tuple[str, ...]) -> pd.DataFrame:
    batch = pd.read_parquet(path)
    required = {*TRAJECTORY_COLUMNS, "split"}
    if not required <= set(batch.columns):
        raise ValueError("trajectory_day27_batch_columns_invalid")
    batch = batch[batch["split"].isin(splits)]
    if batch.empty or not batch["cutoff_day"].eq(CUTOFF_DAY).all():
        raise ValueError("trajectory_day27_batch_cutoff_invalid")
    if batch["model_version"].nunique() != 1 or batch["threshold"].nunique() != 1:
        raise ValueError("trajectory_day27_batch_mixed_models")
    return _finalise(batch)


def _validate_rows(frame: pd.DataFrame) -> None:
    if list(frame.columns) != list(TRAJECTORY_COLUMNS):
        raise ValueError("trajectory_rows_columns_invalid")
    if frame.duplicated(list(_KEY_COLUMNS)).any():
        raise ValueError("trajectory_rows_duplicate_key")
    if frame["model_version"].str.len().gt(_MODEL_VERSION_LIMIT).any():
        raise ValueError("trajectory_model_version_too_long")


class TrajectoryStore:
    """Transactional upsert into `ml_risk_trajectory`."""

    def __init__(self, dsn: str, table: str = TRAJECTORY_TABLE) -> None:
        if not TABLE_NAME_PATTERN.fullmatch(table):
            raise ValueError(f"trajectory_store_table_name_invalid:{table}")
        if not dsn:
            raise ValueError("trajectory_store_dsn_missing")
        self.table = table
        self._engine: Engine = create_engine(_sqlalchemy_dsn(dsn))

    def close(self) -> None:
        self._engine.dispose()

    def ensure_schema(self) -> None:
        """Create the table only if missing; the writer role may lack DDL rights."""
        try:
            with self._engine.begin() as connection:
                if connection.execute(
                    text("SELECT to_regclass(:name)"), {"name": self.table},
                ).scalar() is not None:
                    return
                connection.execute(text(f"""
                    CREATE TABLE {self.table} (
                        code_module varchar(8) NOT NULL,
                        code_presentation varchar(8) NOT NULL,
                        student_key varchar(16) NOT NULL,
                        cutoff_day integer NOT NULL,
                        risk_score double precision,
                        threshold double precision,
                        status varchar(24) NOT NULL,
                        model_version varchar(128) NOT NULL,
                        scored_at timestamptz NOT NULL,
                        PRIMARY KEY ({", ".join(_KEY_COLUMNS)})
                    )
                """))
        except Exception as exc:
            raise ValueError(f"trajectory_store_schema_failed:{type(exc).__name__}") from exc

    def write(self, frame: pd.DataFrame) -> int:
        """Upsert every row in ONE transaction; return the row count."""
        _validate_rows(frame)
        scored_at = datetime.now(UTC)
        rows = [
            {
                **record,
                "risk_score": None if pd.isna(record["risk_score"]) else float(record["risk_score"]),
                "threshold": None if pd.isna(record["threshold"]) else float(record["threshold"]),
                "cutoff_day": int(record["cutoff_day"]),
                "scored_at": scored_at,
            }
            for record in frame.to_dict("records")
        ]
        columns = (*TRAJECTORY_COLUMNS, "scored_at")
        updates = ", ".join(
            f"{name} = EXCLUDED.{name}" for name in columns if name not in _KEY_COLUMNS
        )
        statement = text(
            f"INSERT INTO {self.table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(':' + name for name in columns)}) "
            f"ON CONFLICT ({', '.join(_KEY_COLUMNS)}) DO UPDATE SET {updates}"
        )
        try:
            with self._engine.begin() as connection:
                if rows:
                    connection.execute(statement, rows)
        except Exception as exc:
            raise ValueError(f"trajectory_store_write_failed:{type(exc).__name__}") from exc
        return len(rows)

    def fetch(self) -> pd.DataFrame:
        query = text(
            f"SELECT {', '.join((*TRAJECTORY_COLUMNS, 'scored_at'))} FROM {self.table} "
            "ORDER BY cutoff_day, code_module, code_presentation, student_key"
        )
        with self._engine.connect() as connection:
            return pd.read_sql(query, connection)
