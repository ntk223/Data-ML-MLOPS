"""n_clicks_last_14d is shown to advisors only: never a model input or hash."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator

from learnguard.data.features import build_feature_snapshot, display_facts_path
from learnguard.data.loading import MODEL_FEATURE_COLUMNS
from learnguard.ml.preprocessing import PREPROCESSING_INPUT_COLUMNS
from learnguard.ml.rescore import score_one
from learnguard.ml.scoring import score_snapshot
from tests.test_features import base_tables, write_canonical
from tests.test_preprocessing import preprocessing_run  # noqa: F401 — shared fixture
from tests.test_rescore_contract import SCHEMA, _request
from tests.test_scoring import model_run  # noqa: F401 — shared fixture

FACT = "n_clicks_last_14d"


def _snapshot_without_facts(snapshot: Path, target: Path) -> Path:
    target.mkdir()
    for path in (snapshot, snapshot.with_name(f"{snapshot.stem}.ledger.json")):
        shutil.copy(path, target / path.name)
    return target / snapshot.name


def test_window_is_the_14_days_up_to_cutoff(tmp_path):
    tables = base_tables()
    tables["studentVle"] = pd.DataFrame({
        "code_module": ["AAA"] * 5, "code_presentation": ["2013B"] * 5,
        "id_student": [101] * 5, "id_site": [10] * 5,
        "date": [-5, 13, 14, 27, 28], "sum_click": [1, 2, 4, 8, 16],
    })
    processed = write_canonical(tmp_path, tables)
    result = build_feature_snapshot(processed, tmp_path / "snapshot.parquet", cutoff_day=27)
    facts = pd.read_parquet(display_facts_path(result.snapshot_path)).set_index("id_student")
    assert facts.loc[101, FACT] == 12  # days 14 and 27 only
    assert facts.loc[102, FACT] == 0  # no interaction is zero, not missing
    assert FACT not in pd.read_parquet(result.snapshot_path).columns


def test_fact_is_not_a_model_input():
    assert FACT not in MODEL_FEATURE_COLUMNS
    assert FACT not in PREPROCESSING_INPUT_COLUMNS


def test_batch_scores_are_identical_with_and_without_the_fact(model_run, tmp_path):  # noqa: F811
    _, snapshot, preprocessor, model = model_run
    bare = _snapshot_without_facts(snapshot, tmp_path / "bare")
    frames = []
    for name, path in (("with", snapshot), ("without", bare)):
        report = score_snapshot(
            path, model.artifact_dir, preprocessor.artifact_dir,
            tmp_path / "batches" / name / "predictions.parquet", 0.5, name,
        )
        frames.append(pd.read_parquet(report.output_path))
    with_fact, without_fact = frames
    pd.testing.assert_frame_equal(
        with_fact.drop(columns="features_json"), without_fact.drop(columns="features_json"),
    )
    stored = [json.loads(value) for value in with_fact["features_json"]]
    assert [{k: v for k, v in item.items() if k != FACT} for item in stored] == [
        json.loads(value) for value in without_fact["features_json"]
    ]
    expected = pd.read_parquet(display_facts_path(snapshot))
    assert sorted(item[FACT] for item in stored) == sorted(expected[FACT])


def test_rescore_carries_the_fact_and_ignores_a_stale_file(model_run, tmp_path):  # noqa: F811
    _, snapshot, preprocessor, model = model_run
    bare = _snapshot_without_facts(snapshot, tmp_path / "serving")

    def run(path: Path) -> dict:
        return score_one(
            _request(path), snapshot=str(path), model_dir=str(model.artifact_dir),
            preprocessing_dir=str(preprocessor.artifact_dir),
        )

    full, plain = run(snapshot), run(bare)
    Draft202012Validator(SCHEMA["$defs"]["features"]).validate(json.loads(full["features_json"]))
    assert FACT in json.loads(full["features_json"])
    assert FACT not in json.loads(plain["features_json"])
    assert {**full, "features_json": ""} == {**plain, "features_json": ""}

    stale = pd.read_parquet(display_facts_path(snapshot)).assign(snapshot_version="older")
    stale.to_parquet(display_facts_path(bare), index=False)
    assert FACT not in json.loads(run(bare)["features_json"])
