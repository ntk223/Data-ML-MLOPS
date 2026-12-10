"""Offline report on advisor feedback and final results per model_version.

    python -m learnguard.evaluation.feedback_report \
        --input <GET /feedback/ml-export response.json> --output report.json

Evaluation only: the output holds aggregate counts and rates, no student rows,
and nothing here produces training labels. The input contract is documented in
docs/FEEDBACK_REPORT.md.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from learnguard.data.schema import TARGET_LABELS

INPUT_SCHEMA_VERSION = "feedback-ml-export.v1"
OUTPUT_SCHEMA_VERSION = "feedback-report.v1"
_PREDICTION_FIELDS = frozenset({
    "code_module", "code_presentation", "student_key", "prediction_run_id",
    "model_version", "risk_score", "threshold",
})
# Exact record fields per section; anything else (a name, free text) is refused.
INPUT_FIELDS: dict[str, frozenset[str]] = {
    "assessments": _PREDICTION_FIELDS | {"verdict", "reason_code", "created_at"},
    "deferrals": _PREDICTION_FIELDS | {"prediction_status", "reason_code", "created_at"},
    "manual_flags": _PREDICTION_FIELDS | {"prediction_status", "created_at"},
    "outcomes": _PREDICTION_FIELDS | {
        "prediction_status", "final_result", "source", "simulated", "contacted",
    },
}
VERDICTS = ("agree", "disagree")
REASON_CODES = (
    "not_at_risk", "valid_circumstance", "data_incomplete", "already_supported", "other",
)
DEFERRAL_REASON_CODES = ("overloaded", "already_supported", "not_needed")
MIN_GROUP_SIZE = 10
NOTES = (
    "Assessments and manual flags exist only for students advisors saw (selection bias).",
    ("Contacted students: the intervention can change the result, so a pass does not "
     "show the model was wrong."),
    "In the MVP, final_result replays OULAD and is a simulation.",
    "Evaluation only; never a training label.",
)

Record = dict[str, Any]
Export = dict[str, list[Record]]


def _student(record: Record) -> tuple[str, str, str]:
    return (record["code_module"], record["code_presentation"], record["student_key"])


def _number_or_none(value: object) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _valid(section: str, record: Record) -> str | None:
    """Name of the first invalid field, or None."""
    for name in ("code_module", "code_presentation", "student_key", "model_version"):
        if not isinstance(record[name], str) or not record[name]:
            return name
    for name in ("risk_score", "threshold"):
        if not _number_or_none(record[name]):
            return name
    if section == "assessments":
        if record["verdict"] not in VERDICTS:
            return "verdict"
        if record["reason_code"] not in (None, *REASON_CODES) or (
            record["reason_code"] is not None and record["verdict"] != "disagree"
        ):
            return "reason_code"
    if section == "deferrals" and record["reason_code"] not in DEFERRAL_REASON_CODES:
        return "reason_code"
    if section == "outcomes":
        if record["final_result"] not in tuple(TARGET_LABELS):
            return "final_result"
        for name in ("simulated", "contacted"):
            if not isinstance(record[name], bool):
                return name
    return None


def read_export(path: Path | str) -> Export:
    """Read and validate the export; errors name a record, never a student."""
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or payload.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise ValueError("feedback_export_schema_version")
    export: Export = {}
    for section, fields in INPUT_FIELDS.items():
        records = payload.get(section)
        if not isinstance(records, list):
            raise TypeError(f"feedback_export_section:{section}")
        for index, record in enumerate(records):
            if not isinstance(record, dict) or set(record) != fields:
                raise ValueError(f"feedback_export_fields:{section}[{index}]")
            invalid = _valid(section, record)
            if invalid:
                raise ValueError(f"feedback_export_value:{section}[{index}]:{invalid}")
        export[section] = records
    students = [_student(record) for record in export["outcomes"]]
    if len(students) != len(set(students)):
        raise ValueError("feedback_export_duplicate:outcomes")
    return export


def _rate(part: int, total: int) -> float | None:
    return part / total if total >= MIN_GROUP_SIZE else None


def _agreement(assessments: Sequence[Record]) -> dict[str, object]:
    agree = sum(record["verdict"] == "agree" for record in assessments)
    return {
        "total": len(assessments), "agree": agree, "disagree": len(assessments) - agree,
        "agree_rate": _rate(agree, len(assessments)),
    }


def _reasons(assessments: Sequence[Record]) -> dict[str, object]:
    found = [
        record["reason_code"] or "unspecified"
        for record in assessments if record["verdict"] == "disagree"
    ]
    return {
        "total": len(found),
        "items": {
            code: {"count": found.count(code), "rate": _rate(found.count(code), len(found))}
            for code in (*REASON_CODES, "unspecified")
        },
    }


def _predicted(record: Record) -> int | None:
    """The batch label rule: none for insufficient data, else score >= threshold."""
    if (
        record["prediction_status"] == "insufficient_data"
        or record["risk_score"] is None
        or record["threshold"] is None
    ):
        return None
    return int(record["risk_score"] >= record["threshold"])


def _outcomes(records: Sequence[Record]) -> dict[str, object]:
    """Prediction against final result; at risk = Fail or Withdrawn."""
    pairs = [
        (label, TARGET_LABELS[record["final_result"]])
        for record in records if (label := _predicted(record)) is not None
    ]
    tp, fp = pairs.count((1, 1)), pairs.count((1, 0))
    fn, tn = pairs.count((0, 1)), pairs.count((0, 0))
    return {
        "total": len(records),
        "without_prediction": len(records) - len(pairs),
        "evaluated": len(pairs),
        "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
        "accuracy": _rate(tp + tn, len(pairs)),
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
    }


def _missed(flags: Sequence[Record], results: dict[tuple[str, str, str], str]) -> dict[str, object]:
    """Students an advisor added by hand: a signal of what the list missed."""
    students = {_student(record) for record in flags}
    finished = [results[student] for student in students if student in results]
    at_risk = sum(TARGET_LABELS[result] for result in finished)
    return {
        "advisor_added": len(students),
        "with_final_result": len(finished),
        "ended_at_risk": at_risk,
        "ended_at_risk_rate": _rate(at_risk, len(finished)),
    }


def build_feedback_report(path: Path | str) -> dict[str, object]:
    export = read_export(path)
    results = {_student(record): record["final_result"] for record in export["outcomes"]}
    versions = sorted({
        record["model_version"]
        for section in ("assessments", "deferrals", "manual_flags", "outcomes")
        for record in export[section]
    })
    models = []
    for version in versions:
        group = {
            section: [record for record in records if record["model_version"] == version]
            for section, records in export.items()
        }
        models.append({
            "model_version": version,
            "agreement": _agreement(group["assessments"]),
            "disagreement_reasons": _reasons(group["assessments"]),
            "deferrals": {
                "total": len(group["deferrals"]),
                "by_reason": {
                    code: sum(record["reason_code"] == code for record in group["deferrals"])
                    for code in DEFERRAL_REASON_CODES
                },
            },
            "outcomes": {
                name: _outcomes([
                    record for record in group["outcomes"] if record["contacted"] is contacted
                ])
                for name, contacted in (("contacted", True), ("not_contacted", False))
            },
            "simulated_final_results": sum(record["simulated"] for record in group["outcomes"]),
            "missed_cases": _missed(group["manual_flags"], results),
        })
    return {"schema_version": OUTPUT_SCHEMA_VERSION, "min_group_size": MIN_GROUP_SIZE,
            "notes": list(NOTES), "models": models}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_feedback_report(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
