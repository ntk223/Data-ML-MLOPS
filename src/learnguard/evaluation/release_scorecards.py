"""`learnguard evaluate release`: data, ML and LLM scorecards of the active release.

Reads what is already on disk (and, for the LLM card, the shared PostgreSQL store, read
only). It never trains, never changes a model or release, and never loads holdout rows.
A card whose inputs are missing is skipped with the reason; nothing is copied from an
earlier run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from learnguard.evaluation.data_gate import run_data_gate
from learnguard.evaluation.llm_gate import resolve_pg_dsn, run_llm_gate
from learnguard.evaluation.ml_gate import run_ml_gate
from learnguard.evaluation.scorecard import Scorecard, publish_evaluation_run
from learnguard.ml.adapters import XGBOOST_MODEL_TYPE
from learnguard.ml.preprocessing import _validate_run_id
from learnguard.ml.release import load_and_verify_model_release

ACTIVE_RELEASE_POINTER = Path("model-releases") / "active_release.json"
SERVING_DIRNAME = "serving"


class _InputsMissing(Exception):
    """A scorecard cannot be computed because an input does not exist."""


@dataclass
class ReleaseEvaluation:
    """What one run published, skipped and failed to compute."""

    scorecards: list[Scorecard] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    run_dir: Path | None = None


def load_active_release(artifacts_dir: Path) -> dict[str, Any] | None:
    """Current entry of `active-model-release.v1`; None when nothing was promoted yet."""
    pointer = artifacts_dir / ACTIVE_RELEASE_POINTER
    if not pointer.is_file():
        return None
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    entry = payload.get("current_release") if isinstance(payload, dict) else None
    if not isinstance(entry, dict) or not entry.get("release_id"):
        raise ValueError(f"active_release_pointer_invalid:{pointer}")
    return entry


def _ledger(snapshot: Path) -> Path:
    return snapshot.with_name(f"{snapshot.stem}.ledger.json")


def _require(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise _InputsMissing(f"missing {', '.join(missing)}")


def _entry_path(entry: dict[str, Any], key: str) -> Path:
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise _InputsMissing(f"the active release entry has no {key}")
    return Path(value)


def _serving_snapshot(artifacts_dir: Path, entry: dict[str, Any]) -> Path | None:
    """Last scored cohort, only when `serving/` still names the active release's model."""
    serving = artifacts_dir / SERVING_DIRNAME
    snapshot = serving / "scoring" / "snapshot.parquet"
    model_dir = entry.get("model_dir")
    if not model_dir or not snapshot.is_file() or not _ledger(snapshot).is_file():
        return None
    if (serving / "model").resolve() != Path(model_dir).resolve():
        return None
    return snapshot.resolve()


def _data_card(artifacts_dir: Path, entry: dict[str, Any] | None, run_id: str) -> Scorecard:
    if entry is None:
        raise _InputsMissing("no active model release")
    value = entry.get("baseline_snapshot_path")
    training = Path(value) if isinstance(value, str) and value else None
    if training is not None and not (training.is_file() and _ledger(training).is_file()):
        training = None
    current = _serving_snapshot(artifacts_dir, entry) or training
    if current is None:
        raise _InputsMissing(
            "neither the scored snapshot (serving/scoring) nor the release's training "
            "snapshot exists with its ledger"
        )
    baseline = training
    if baseline is not None and baseline.resolve() == current.resolve():
        baseline = None  # comparing a snapshot with itself would report a meaningless pass
    return run_data_gate(current, baseline, run_id, include_holdout=False)


def _ml_card(entry: dict[str, Any] | None, run_id: str, min_roc_auc: float) -> Scorecard:
    if entry is None:
        raise _InputsMissing("no active model release")
    release_dir = _entry_path(entry, "release_dir")
    snapshot = _entry_path(entry, "baseline_snapshot_path")
    _require(release_dir / "release.manifest.json", snapshot, _ledger(snapshot))
    release = load_and_verify_model_release(release_dir, snapshot)
    # An XGBoost release carries its Logistic rollback release: compare against it, as at promotion.
    baseline_model = baseline_preprocessing = None
    rollback_dir = release_dir / "rollback_release"
    if release.manifest.get("model_type") == XGBOOST_MODEL_TYPE and rollback_dir.is_dir():
        rollback = load_and_verify_model_release(rollback_dir, snapshot)
        baseline_model = rollback.model_artifact_dir
        baseline_preprocessing = rollback.preprocessing_artifact_dir
    card = run_ml_gate(
        release.model_artifact_dir, release.preprocessing_artifact_dir, snapshot, run_id,
        min_roc_auc=min_roc_auc, baseline_model_dir=baseline_model,
        baseline_preprocessing_artifact_dir=baseline_preprocessing,
    )
    if any(check.observed.get("reason") == "model_load_failed" for check in card.checks):
        raise RuntimeError("ml_scorecard_model_load_failed")
    return card


def _llm_card(
    pg_dsn: str | None, run_id: str, limit: int, judge_sample: int,
) -> Scorecard:
    dsn = resolve_pg_dsn(pg_dsn)
    if not dsn:
        raise _InputsMissing("no --pg-dsn and LEARNGUARD_PG_DSN is empty")
    card = run_llm_gate(dsn, run_id, limit=limit, judge_sample=judge_sample)
    statuses = {check.id: check.status for check in card.checks}
    if statuses.pop("llm_store_reachable") == "fail":
        # The gate's detail repeats the driver message; keep it out of logs and files.
        raise RuntimeError("llm_store_unreachable")
    if all(status == "skipped" for status in statuses.values()):
        raise _InputsMissing("the store has no LLM calls, briefs or advisor decisions")
    return card


def publish_release_scorecards(
    artifacts_dir: Path | str,
    run_id: str,
    *,
    evaluations_dir: Path | str | None = None,
    pg_dsn: str | None = None,
    min_roc_auc: float = 0.70,
    limit: int = 5000,
    judge_sample: int = 0,
) -> ReleaseEvaluation:
    """Compute every card that has its inputs and publish them as one atomic run.

    Raises for a bad run id, a corrupt release pointer or a failed publish. A gate that
    crashes is recorded in `errors` and does not stop the other cards.
    """
    artifacts_dir = Path(artifacts_dir)
    run_id = _validate_run_id(run_id)
    entry = load_active_release(artifacts_dir)
    result = ReleaseEvaluation()
    builders = {
        "data": lambda: _data_card(artifacts_dir, entry, run_id),
        "ml": lambda: _ml_card(entry, run_id, min_roc_auc),
        "llm": lambda: _llm_card(pg_dsn, run_id, limit, judge_sample),
    }
    for subject, build in builders.items():
        try:
            card = build()
        except _InputsMissing as exc:
            result.skipped[subject] = str(exc)
            continue
        except Exception as exc:  # noqa: BLE001 - one broken card must not hide the others
            result.errors[subject] = f"{type(exc).__name__}: {exc}"
            continue
        if entry is not None and subject != "llm":
            card.inputs["release_id"] = str(entry["release_id"])
        result.scorecards.append(card)
    if result.scorecards:
        result.run_dir = publish_evaluation_run(
            artifacts_dir, run_id, result.scorecards, evaluations_dir=evaluations_dir,
        )
    return result
