"""F5 risk trajectory: per-cutoff models, leakage guard and the shared table."""

import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from learnguard.cli import build_parser
from learnguard.ml.scoring import PREDICTION_COLUMNS, _pseudonymous_key
from learnguard.ml.trajectory import (
    TRAJECTORY_COLUMNS,
    TRAJECTORY_CUTOFF_DAYS,
    TrajectoryStore,
    run_trajectory,
)

PG_DSN = "postgresql://learnguard:learnguard@localhost:5432/learnguard"
PRESENTATIONS = ("2013B", "2013J", "2014B", "2014J")


def synthetic_tables(per_presentation: int = 90) -> dict[str, pd.DataFrame]:
    """Small OULAD-shaped tables; engagement drives the outcome."""
    rng = np.random.default_rng(7)
    info, registration, clicks, submissions, courses, assessments = [], [], [], [], [], []
    student = 1000
    for index, presentation in enumerate(PRESENTATIONS):
        courses.append(("AAA", presentation, 240))
        ids = [index * 10 + offset for offset in range(1, 5)]
        for assessment_id, day in zip(ids, (10, 25, 40, 50)):
            assessments.append((assessment_id, "AAA", presentation, "TMA", float(day), 25.0))
        for position in range(per_presentation):
            student += 1
            ability = float(rng.uniform())
            at_risk = ability + rng.normal(0, 0.25) < 0.5
            withdrawal = np.nan
            if position % 15 == 0:
                withdrawal, at_risk = 20.0, True
            elif position % 15 == 1:
                withdrawal, at_risk = 48.0, True
            result = "Withdrawn" if not np.isnan(withdrawal) else ("Fail" if at_risk else "Pass")
            info.append((
                "AAA", presentation, student, "M" if position % 2 else "F", "Wales",
                "A Level or Equivalent", "20-30%", "0-35", int(position % 3), 60, "N", result,
            ))
            registration.append(("AAA", presentation, student, -10.0, withdrawal))
            for day in (-3, 2, 9, 16, 23, 30, 37, 44, 52):
                amount = int(rng.poisson(2 + 30 * ability))
                if amount and position % 31 != 2:
                    clicks.append(("AAA", presentation, student, 10, day, amount))
            for assessment_id, day in zip(ids, (10, 25, 40, 50)):
                if rng.uniform() < 0.3 + 0.6 * ability and position % 31 != 2:
                    score = float(np.clip(30 + 70 * ability + rng.normal(0, 8), 0, 100))
                    submissions.append((assessment_id, student, day - 1, 0, score))
    keys = ["code_module", "code_presentation", "id_student"]
    return {
        "courses": pd.DataFrame(courses, columns=[
            "code_module", "code_presentation", "module_presentation_length"]),
        "assessments": pd.DataFrame(assessments, columns=[
            "id_assessment", "code_module", "code_presentation", "assessment_type",
            "date", "weight"]),
        "studentInfo": pd.DataFrame(info, columns=[
            *keys, "gender", "region", "highest_education", "imd_band", "age_band",
            "num_of_prev_attempts", "studied_credits", "disability", "final_result"]),
        "studentRegistration": pd.DataFrame(registration, columns=[
            *keys, "date_registration", "date_unregistration"]),
        "studentVle": pd.DataFrame(clicks, columns=[*keys, "id_site", "date", "sum_click"]),
        "studentAssessment": pd.DataFrame(submissions, columns=[
            "id_assessment", "id_student", "date_submitted", "is_banked", "score"]),
    }


def write_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(directory / f"{name}.parquet", index=False)
    return directory


@pytest.fixture(scope="module")
def trajectory_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("trajectory")
    tables = synthetic_tables()
    processed = write_tables(root / "processed", tables)
    result = run_trajectory(processed, root / "artifacts", "traj-1")
    return root, tables, result


def test_four_cutoffs_use_week_end_days():
    assert TRAJECTORY_CUTOFF_DAYS == (13, 27, 41, 55)


def test_rows_follow_the_table_contract(trajectory_run):
    _, _, result = trajectory_run
    frame = pd.read_parquet(result.rows_path)
    assert list(frame.columns) == list(TRAJECTORY_COLUMNS)
    assert sorted(frame["cutoff_day"].unique()) == list(TRAJECTORY_CUTOFF_DAYS)
    assert not frame.duplicated(
        ["code_module", "code_presentation", "student_key", "cutoff_day"]).any()
    assert set(frame["status"]) <= {"scored", "manual_review", "insufficient_data"}
    assert "insufficient_data" in set(frame["status"])
    assert frame.loc[frame["status"] == "scored", "risk_score"].between(0, 1).all()
    assert frame.loc[frame["status"] != "scored", "risk_score"].isna().all()
    assert set(frame["code_presentation"]) == {"2013B", "2013J", "2014B"}  # no holdout
    # one model per cutoff
    assert frame.groupby("cutoff_day")["model_version"].nunique().eq(1).all()
    assert frame["model_version"].nunique() == len(TRAJECTORY_CUTOFF_DAYS)


def test_withdrawn_students_leave_from_their_withdrawal_cutoff(trajectory_run):
    _, tables, result = trajectory_run
    frame = pd.read_parquet(result.rows_path)
    registration = tables["studentRegistration"]
    row = registration[registration["date_unregistration"] == 20.0].iloc[0]
    key = _pseudonymous_key("AAA", row["code_presentation"], row["id_student"])
    own = frame[(frame["student_key"] == key)
                & (frame["code_presentation"] == row["code_presentation"])]
    assert own["cutoff_day"].tolist() == [13]


def test_report_has_validation_metrics_per_cutoff(trajectory_run):
    _, _, result = trajectory_run
    report = json.loads(result.report_path.read_text())
    assert report["schema_version"] == "trajectory-report.v1"
    assert report["metrics_split"] == "validation"
    assert [item["cutoff_day"] for item in report["cutoffs"]] == list(TRAJECTORY_CUTOFF_DAYS)
    for item in report["cutoffs"]:
        assert item["leakage_audit"] == "ok"
        assert 0 <= item["metrics"]["roc_auc"] <= 1
        assert 0 <= item["threshold"] <= 1
        assert item["excluded_withdrawn_by_cutoff"] >= 0


def test_data_after_a_cutoff_cannot_change_that_cutoff(trajectory_run, tmp_path):
    _, tables, result = trajectory_run
    changed = {name: frame.copy() for name, frame in tables.items()}
    later = changed["studentVle"]["date"] > 13
    changed["studentVle"].loc[later, "sum_click"] += 500
    changed["studentAssessment"].loc[
        changed["studentAssessment"]["date_submitted"] > 13, "score"] = 0.0
    processed = write_tables(tmp_path / "processed", changed)
    other = run_trajectory(processed, tmp_path / "artifacts", "traj-2", cutoff_days=(13,))
    columns = ["code_presentation", "student_key", "risk_score", "status"]
    before = pd.read_parquet(result.rows_path)
    pd.testing.assert_frame_equal(
        before[before["cutoff_day"] == 13][columns].reset_index(drop=True),
        pd.read_parquet(other.rows_path)[columns],
    )


def test_existing_run_id_is_refused(trajectory_run):
    root, _, _ = trajectory_run
    with pytest.raises(FileExistsError, match="trajectory_run_id_exists"):
        run_trajectory(root / "processed", root / "artifacts", "traj-1")


def _published_batch(path: Path, cutoff_day: int) -> Path:
    base = {name: None for name in PREDICTION_COLUMNS}
    rows = [
        {**base, "student_key": "a" * 16, "status": "scored", "risk_score": 0.9},
        {**base, "student_key": "b" * 16, "status": "manual_review", "risk_score": 0.5},
        {**base, "student_key": "c" * 16, "status": "insufficient_data", "risk_score": 0.7},
    ]
    for row in rows:
        row.update(code_module="AAA", code_presentation="2014B", split="validation",
                   threshold=0.8, model_version="published-model", cutoff_day=cutoff_day)
    pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS)).to_parquet(path, index=False)
    return path


def test_day27_point_comes_from_the_published_batch(trajectory_run, tmp_path):
    root, _, _ = trajectory_run
    batch = _published_batch(tmp_path / "predictions.parquet", 27)
    result = run_trajectory(
        root / "processed", tmp_path / "artifacts", "traj-27",
        cutoff_days=(27,), day27_predictions=batch,
    )
    frame = pd.read_parquet(result.rows_path)
    assert frame["model_version"].eq("published-model").all()
    assert frame["threshold"].eq(0.8).all()
    assert frame["risk_score"].tolist()[0] == 0.9
    assert frame["risk_score"].isna().tolist() == [False, True, True]
    report = json.loads(result.report_path.read_text())
    assert report["cutoffs"][0]["source"] == "published_predictions"
    assert report["cutoffs"][0]["metrics"] is None
    with pytest.raises(ValueError, match="trajectory_day27_batch_cutoff_invalid"):
        run_trajectory(
            root / "processed", tmp_path / "artifacts", "traj-bad", cutoff_days=(27,),
            day27_predictions=_published_batch(tmp_path / "bad.parquet", 41),
        )


@pytest.fixture
def store():
    table = f"traj_test_{uuid.uuid4().hex[:10]}"
    instance = TrajectoryStore(PG_DSN, table=table)
    try:
        instance.ensure_schema()
    except ValueError:
        pytest.skip("postgres unavailable")
    yield instance
    with create_engine(PG_DSN.replace("postgresql://", "postgresql+psycopg://")).begin() as db:
        db.execute(text(f"DROP TABLE IF EXISTS {table}"))
    instance.close()


def test_store_upserts_one_row_per_student_and_cutoff(trajectory_run, store):
    _, _, result = trajectory_run
    frame = pd.read_parquet(result.rows_path)
    assert store.write(frame) == len(frame)
    store.ensure_schema()
    assert store.write(frame) == len(frame)
    stored = store.fetch()
    assert len(stored) == len(frame)
    assert list(stored.columns) == [*TRAJECTORY_COLUMNS, "scored_at"]
    assert stored["scored_at"].notna().all()
    assert stored["risk_score"].isna().sum() == frame["risk_score"].isna().sum()
    assert not np.isnan(stored["risk_score"].dropna()).any()


def test_cli_parser_accepts_the_trajectory_job():
    args = build_parser().parse_args([
        "ml", "trajectory", "--processed-dir", "p", "--run-id", "t",
        "--day27-predictions", "b.parquet",
    ])
    assert args.command == "trajectory"
    assert args.pg_table == "ml_risk_trajectory"
