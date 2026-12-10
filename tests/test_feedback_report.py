"""Offline feedback report per model_version (ba-srs/04-feedback-loop item 5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from learnguard.evaluation.feedback_report import build_feedback_report, main


def _record(index: int, **values: object) -> dict[str, object]:
    return {
        "code_module": "AAA", "code_presentation": "2014B",
        "student_key": f"{index:016x}", "prediction_run_id": "run-1",
        "model_version": "model-a", "risk_score": 0.8, "threshold": 0.5, **values,
    }


def _assessment(index: int, verdict: str, reason: str | None = None, **values: object) -> dict:
    return _record(index, verdict=verdict, reason_code=reason, created_at="t", **values)


def _outcome(index: int, result: str, **values: object) -> dict:
    return _record(index, **{
        "prediction_status": "scored", "final_result": result, "source": "oulad_replay",
        "simulated": True, "contacted": False, **values,
    })


def _flag(index: int) -> dict:
    return _record(index, prediction_status="scored", created_at="t", risk_score=0.1)


def test_deferrals_report_fixed_reasons_and_deferral_only_models(tmp_path):
    deferrals = [
        _record(i, prediction_status="scored", reason_code=reason, created_at="t")
        for i, reason in enumerate(["overloaded"] * 8 + ["not_needed"] * 2)
    ]
    deferrals.append(_record(20, model_version="model-b", prediction_status="scored",
                             reason_code="already_supported", created_at="t"))
    first, second = _report(tmp_path, deferrals=deferrals)["models"]
    assert first["deferrals"] == {"total": 10, "by_reason": {
        "overloaded": 8, "already_supported": 0, "not_needed": 2,
    }}
    assert second["deferrals"]["by_reason"]["already_supported"] == 1


def test_deferral_rejects_unknown_reason(tmp_path):
    record = _record(1, prediction_status="scored", reason_code="free text", created_at="t")
    with pytest.raises(ValueError, match="value.*reason_code"):
        _report(tmp_path, deferrals=[record])


def _write(path: Path, **sections: list) -> Path:
    body = {
        "schema_version": "feedback-ml-export.v1", "generated_at": "t",
        "assessments": [], "deferrals": [], "manual_flags": [], "outcomes": [], **sections,
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _report(tmp_path: Path, **sections: list) -> dict:
    return build_feedback_report(_write(tmp_path / "export.json", **sections))


def test_report_per_model_version_splits_contacted(tmp_path):
    assessments = [_assessment(i, "agree") for i in range(8)]
    assessments += [_assessment(i, "disagree", "not_at_risk") for i in range(8, 12)]
    assessments += [_assessment(200, "disagree", model_version="model-b")]
    outcomes = [_outcome(i, "Fail" if i < 9 else "Pass", contacted=True) for i in range(12)]
    outcomes += [_outcome(100 + i, "Withdrawn", risk_score=0.1) for i in range(3)]
    report = _report(tmp_path, assessments=assessments, outcomes=outcomes)
    assert report["schema_version"] == "feedback-report.v1"
    assert report["min_group_size"] == 10
    first, second = report["models"]
    assert (first["model_version"], second["model_version"]) == ("model-a", "model-b")
    assert first["agreement"] == {"total": 12, "agree": 8, "disagree": 4, "agree_rate": 8 / 12}
    assert first["disagreement_reasons"]["total"] == 4
    assert first["disagreement_reasons"]["items"]["not_at_risk"] == {"count": 4, "rate": None}
    assert second["disagreement_reasons"]["items"]["unspecified"]["count"] == 1
    contacted = first["outcomes"]["contacted"]
    assert (contacted["true_positive"], contacted["false_positive"]) == (9, 3)
    assert (contacted["precision"], contacted["accuracy"]) == (0.75, 0.75)
    assert contacted["recall"] is None  # 9 at-risk students: under 10
    others = first["outcomes"]["not_contacted"]
    assert (others["total"], others["false_negative"], others["accuracy"]) == (3, 3, None)
    assert first["simulated_final_results"] == 15


def test_rates_are_hidden_under_ten_and_shown_at_ten(tmp_path):
    nine = _report(tmp_path, assessments=[_assessment(i, "agree") for i in range(9)])
    assert nine["models"][0]["agreement"]["agree_rate"] is None
    assert nine["models"][0]["agreement"]["total"] == 9
    ten = _report(tmp_path, assessments=[_assessment(i, "agree") for i in range(10)])
    assert ten["models"][0]["agreement"]["agree_rate"] == 1.0


def test_missed_cases_and_unscored_outcomes(tmp_path):
    model = _report(
        tmp_path,
        manual_flags=[_flag(1), _flag(1), _flag(2), _flag(3)],
        outcomes=[
            _outcome(1, "Fail"), _outcome(2, "Pass"),
            _outcome(4, "Pass", prediction_status="insufficient_data"),
            _outcome(5, "Fail", risk_score=None),
        ],
    )["models"][0]
    assert model["missed_cases"] == {
        "advisor_added": 3, "with_final_result": 2, "ended_at_risk": 1,
        "ended_at_risk_rate": None,
    }
    group = model["outcomes"]["not_contacted"]
    assert (group["total"], group["without_prediction"], group["evaluated"]) == (4, 2, 2)


def test_output_holds_aggregates_only(tmp_path):
    source = _write(tmp_path / "export.json", outcomes=[_outcome(i, "Fail") for i in range(12)])
    output = tmp_path / "report.json"
    assert main(["--input", str(source), "--output", str(output)]) == 0
    text = output.read_text(encoding="utf-8")
    assert f"{3:016x}" not in text
    for banned in ("student_key", "label", "id_student"):
        assert banned not in json.dumps(json.loads(text)["models"])


@pytest.mark.parametrize("sections,error", [
    ({"schema_version": "v2"}, "feedback_export_schema_version"),
    ({"outcomes": None}, "feedback_export_section:outcomes"),
    ({"assessments": [_assessment(1, "agree", advisor_id=7)]}, "feedback_export_fields"),
    ({"assessments": [_assessment(1, "maybe")]}, "value.*verdict"),
    ({"assessments": [_assessment(1, "agree", "other")]}, "value.*reason_code"),
    ({"assessments": [_assessment(1, "disagree", "because")]}, "value.*reason_code"),
    ({"outcomes": [_outcome(1, "Unknown")]}, "value.*final_result"),
    ({"outcomes": [_outcome(1, "Fail", contacted="no")]}, "value.*contacted"),
    ({"outcomes": [_outcome(1, "Fail", model_version="")]}, "value.*model_version"),
    ({"outcomes": [_outcome(1, "Fail"), _outcome(1, "Pass")]}, "feedback_export_duplicate"),
])
def test_invalid_exports_are_rejected(tmp_path, sections, error):
    with pytest.raises((TypeError, ValueError), match=error):
        _report(tmp_path, **sections)
