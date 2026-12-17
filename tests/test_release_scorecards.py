"""`learnguard evaluate release`: cards of the active release, no training, no holdout."""

from __future__ import annotations

import json
import shutil
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from learnguard.cli import main
from learnguard.evaluation import llm_gate
from learnguard.evaluation.db_reader import LlmStoreData
from learnguard.evaluation.scorecard import GateCheck, Scorecard
from learnguard.ml.benchmark import run_benchmark
from learnguard.ml.preprocessing import build_preprocessing_artifact
from learnguard.ml.release import (
    build_model_release,
    build_validation_evaluation_artifact,
)
from learnguard.ml.training import train_logistic_baseline
from tests.test_evaluation_gates import (
    _synthetic_snapshot_frame,
    _write_synthetic_snapshot,
)
from tests.test_llm_gate import _data


@pytest.fixture(scope="module")
def promoted(tmp_path_factory):
    """A snapshot and a verified Logistic release built from it."""
    root = tmp_path_factory.mktemp("release-scorecards")
    snapshot = _write_synthetic_snapshot(root / "snap", _synthetic_snapshot_frame())
    build = root / "build"
    pre = build_preprocessing_artifact(snapshot, build, "pre")
    model = train_logistic_baseline(snapshot, pre.artifact_dir, build, "model")
    benchmark = run_benchmark(
        snapshot, pre.artifact_dir, build, "validation", evaluation_scope="validation_only",
    )
    evaluation = build_validation_evaluation_artifact(
        snapshot, benchmark.artifact_dir, model.artifact_dir, pre.artifact_dir,
        build, "evaluation",
    )
    release = build_model_release(
        snapshot, model.artifact_dir, pre.artifact_dir, evaluation.artifact_dir,
        build, "production",
    )
    return snapshot, release.artifact_dir


@pytest.fixture()
def artifacts(promoted, tmp_path, monkeypatch):
    monkeypatch.delenv("LEARNGUARD_PG_DSN", raising=False)
    snapshot, release_dir = promoted
    root = tmp_path / "artifacts"
    shutil.copytree(release_dir, root / "model-releases" / "release-r1")
    shutil.copytree(snapshot.parent, root / "snapshots" / "r1")
    release = root / "model-releases" / "release-r1"
    _write_pointer(root, {
        "release_id": "release-r1",
        "release_dir": str(release),
        "model_dir": str(release / "model"),
        "baseline_snapshot_path": str(root / "snapshots" / "r1" / "snapshot.parquet"),
    })
    return root


def _write_pointer(root: Path, entry: dict) -> None:
    (root / "model-releases" / "active_release.json").write_text(json.dumps(
        {"schema_version": "active-model-release.v1", "current_release": entry},
    ))


def _serve(root: Path, model_dir: Path) -> Path:
    scoring = root / "serving" / "scoring"
    shutil.copytree(root / "snapshots" / "r1", scoring)
    (root / "serving" / "model").symlink_to(model_dir)
    return scoring / "snapshot.parquet"


def _run(root: Path, out: Path, *extra: str) -> int:
    return main([
        "evaluate", "release", "--artifacts-dir", str(root),
        "--evaluations-dir", str(out), "--run-id", "daily", *extra,
    ])


def _strict(path: Path) -> dict:
    def refuse(value: str):
        raise AssertionError(f"non-standard JSON constant {value} in {path.name}")

    return json.loads(path.read_text(), parse_constant=refuse)


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_publishes_data_and_ml_without_changing_artifacts_or_reading_holdout(
    artifacts, tmp_path, monkeypatch, capsys,
):
    reads = []
    original = pd.read_parquet

    def spy(path, *args, **kwargs):
        frame = original(path, *args, **kwargs)
        if "split" in frame.columns:
            reads.append(set(frame["split"]))
        return frame

    monkeypatch.setattr(pd, "read_parquet", spy)
    before = _tree(artifacts)
    out = tmp_path / "evaluations"

    assert _run(artifacts, out) == 0

    assert _tree(artifacts) == before
    assert reads and not any("holdout" in splits for splits in reads)
    run = out / "daily"
    assert [path.name for path in out.iterdir()] == ["daily"]
    manifest = _strict(run / "manifest.json")
    assert manifest["subjects"] == ["data", "ml"]
    assert set(manifest["scorecards"]) == {"eval_data.json", "eval_ml.json"}
    assert "model_evaluation_report.json" in manifest["reports"]
    success = _strict(run / "success.json")
    assert success["manifest_sha256"] == sha256((run / "manifest.json").read_bytes()).hexdigest()
    ml = _strict(run / "eval_ml.json")
    assert ml["inputs"]["release_id"] == "release-r1"
    assert {c["id"]: c["status"] for c in ml["checks"]}["validation_metrics"] == "pass"
    data = _strict(run / "eval_data.json")
    assert data["inputs"]["excluded_split"] == "holdout"
    assert data["inputs"]["baseline_snapshot"] is None
    assert "SKIPPED llm: no --pg-dsn" in capsys.readouterr().out


def test_data_card_uses_the_scored_snapshot_of_the_active_model(artifacts, tmp_path):
    scoring = _serve(artifacts, artifacts / "model-releases" / "release-r1" / "model")

    assert _run(artifacts, tmp_path / "out") == 0

    inputs = _strict(tmp_path / "out" / "daily" / "eval_data.json")["inputs"]
    assert inputs["snapshot"] == str(scoring.resolve())
    assert inputs["baseline_snapshot"].endswith("snapshots/r1/snapshot.parquet")


def test_serving_links_of_another_model_are_ignored(artifacts, tmp_path):
    _serve(artifacts, tmp_path)

    assert _run(artifacts, tmp_path / "out") == 0

    inputs = _strict(tmp_path / "out" / "daily" / "eval_data.json")["inputs"]
    assert inputs["snapshot"].endswith("snapshots/r1/snapshot.parquet")


def test_without_an_active_release_nothing_is_written(artifacts, tmp_path, capsys):
    (artifacts / "model-releases" / "active_release.json").unlink()

    assert _run(artifacts, tmp_path / "out") == 0

    assert not (tmp_path / "out").exists()
    output = capsys.readouterr().out
    assert "SKIPPED data: no active model release" in output
    assert "SKIPPED ml: no active model release" in output


def test_missing_release_directory_skips_only_the_ml_card(artifacts, tmp_path, capsys):
    shutil.rmtree(artifacts / "model-releases" / "release-r1")

    assert _run(artifacts, tmp_path / "out") == 0

    assert _strict(tmp_path / "out" / "daily" / "manifest.json")["subjects"] == ["data"]
    assert "SKIPPED ml: missing" in capsys.readouterr().out


def test_tampered_release_is_an_error_and_the_other_card_is_published(
    artifacts, tmp_path, capsys,
):
    model = artifacts / "model-releases" / "release-r1" / "model" / "model.joblib"
    model.write_bytes(model.read_bytes() + b"tamper")

    assert _run(artifacts, tmp_path / "out") == 1

    assert _strict(tmp_path / "out" / "daily" / "manifest.json")["subjects"] == ["data"]
    assert "ERROR ml: ValueError" in capsys.readouterr().err


def test_corrupt_pointer_and_reused_run_id_are_command_errors(artifacts, tmp_path):
    out = tmp_path / "out"
    assert _run(artifacts, out) == 0
    published = _tree(out)
    assert _run(artifacts, out) == 2
    assert _tree(out) == published
    (artifacts / "model-releases" / "active_release.json").write_text("{")
    assert _run(artifacts, tmp_path / "other") == 2
    assert not (tmp_path / "other").exists()


def _fake_store(data: LlmStoreData | None):
    class Reader:
        REQUIRED_TABLES = llm_gate.LlmStoreReader.REQUIRED_TABLES

        def __init__(self, dsn):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def fetch(self, limit):
            if data is None:
                raise OSError("connection refused for secret-dsn")
            return data

    return Reader


@pytest.mark.parametrize(("store", "code", "published", "message"), [
    (_data(), 0, True, "scorecard llm"),
    (_data(calls=(), briefs=(), decisions=()), 0, False, "SKIPPED llm"),
    (None, 1, False, "ERROR llm: RuntimeError: llm_store_unreachable"),
])
def test_llm_card(
    artifacts, tmp_path, monkeypatch, capsys, store, code, published, message,
):
    monkeypatch.setattr(llm_gate, "LlmStoreReader", _fake_store(store))
    for name in llm_gate.LLM_API_KEY_ENV_VARS:
        monkeypatch.setenv(name, "unused-key")

    assert _run(artifacts, tmp_path / "out", "--pg-dsn", "secret-dsn") == code

    manifest = _strict(tmp_path / "out" / "daily" / "manifest.json")
    assert ("llm" in manifest["subjects"]) is published
    captured = capsys.readouterr()
    assert message in captured.out + captured.err
    assert "secret-dsn" not in captured.out + captured.err
    written = (tmp_path / "out" / "daily").iterdir()
    assert all("secret-dsn" not in path.read_text() for path in written)


def test_non_finite_observations_are_published_as_null():
    card = Scorecard(run_id="r", subject="ml", checks=[
        GateCheck("c", "n", "pass", {"a": float("nan"), "b": [float("inf")]}),
    ])
    assert card.to_dict()["checks"][0]["observed"] == {"a": None, "b": [None]}
