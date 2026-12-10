"""`python -m learnguard.ml.rescore` output matches the versioned schema."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator

from learnguard.ml.rescore import score_one
from learnguard.ml.scoring import PREDICTION_COLUMNS, _pseudonymous_key
from tests.test_evaluation_gates import (  # noqa: F401 — shared fixture
    _write_synthetic_snapshot,
    ml_stack,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
SCHEMA = json.loads((CONTRACTS / "rescore-output.v1.schema.json").read_text())


def _request(snapshot: Path) -> dict:
    row = pd.read_parquet(snapshot).query("split == 'validation'").iloc[0]
    return {
        "code_module": str(row.code_module),
        "code_presentation": str(row.code_presentation),
        "student_key": _pseudonymous_key(row.code_module, row.code_presentation, row.id_student),
        "cutoff_day": 27, "split": "validation", "threshold": 0.5,
    }


def test_schema_is_valid_and_covers_the_prediction_columns():
    Draft202012Validator.check_schema(SCHEMA)
    assert SCHEMA["additionalProperties"] is False
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == set(PREDICTION_COLUMNS)


def test_example_fixture_matches_schema():
    example = json.loads((CONTRACTS / "rescore-output.v1.example.json").read_text())
    Draft202012Validator(SCHEMA).validate(example)


def test_worker_process_output_matches_schema(ml_stack):  # noqa: F811
    _, snapshot, pre, model = ml_stack
    completed = subprocess.run(
        [sys.executable, "-m", "learnguard.ml.rescore", "--snapshot", str(snapshot),
         "--model-dir", str(model.artifact_dir), "--preprocessing-dir", str(pre.artifact_dir)],
        input=json.dumps(_request(snapshot)), text=True, capture_output=True, check=True,
    )
    output = json.loads(completed.stdout)
    Draft202012Validator(SCHEMA).validate(output)
    for field, name in (("features_json", "features"), ("top_signals_json", "top_signals")):
        Draft202012Validator(SCHEMA["$defs"][name]).validate(json.loads(output[field]))


def test_insufficient_data_output_matches_schema(ml_stack, tmp_path):  # noqa: F811
    _, snapshot, pre, model = ml_stack
    frame = pd.read_parquet(snapshot)
    frame.loc[frame["split"] == "validation", "insufficient_data"] = True
    serving = _write_synthetic_snapshot(tmp_path, frame)
    output = score_one(
        _request(serving), snapshot=str(serving), model_dir=str(model.artifact_dir),
        preprocessing_dir=str(pre.artifact_dir), training_snapshot=str(snapshot),
    )
    Draft202012Validator(SCHEMA).validate(output)
    assert output["status"] == "insufficient_data"
    assert output["predicted_label"] is None


def test_schema_rejects_extra_and_inconsistent_fields():
    example = json.loads((CONTRACTS / "rescore-output.v1.example.json").read_text())
    validator = Draft202012Validator(SCHEMA)
    assert not validator.is_valid({**example, "id_student": 1})
    assert not validator.is_valid({**example, "status": "insufficient_data"})
