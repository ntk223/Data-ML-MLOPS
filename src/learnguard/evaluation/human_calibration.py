"""AI-06 tooling: blank 30-brief dual-rater sheet and agreement computation.

    python -m learnguard.evaluation.human_calibration template --out sheet.csv
    python -m learnguard.evaluation.human_calibration agreement --sheet sheet.csv

Scores are only ever typed by people (rater1_*, rater2_*) or copied from a real
judge run (judge_*). Anything not filled in is reported as null.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from sklearn.metrics import cohen_kappa_score

from learnguard.evaluation.llm_judge import JUDGE_CRITERIA

CASE_COUNT = 30
GUIDELINE_CRITERION = "guideline_adherence"
CRITERIA = (*JUDGE_CRITERIA, GUIDELINE_CRITERION)
# NFR-LLM1: LLM-as-a-Judge >= 3.5 / 5.0.
PASS_MEAN = 3.5
SCORES = (1, 2, 3, 4, 5)
TEMPLATE_COLUMNS = (
    "case_no", "brief_id", "prediction_status",
    *(f"{rater}_{name}" for rater in ("rater1", "rater2") for name in CRITERIA),
    *(f"judge_{name}" for name in JUDGE_CRITERIA),
    "rater1_note", "rater2_note",
)


def write_template(path: Path | str) -> Path:
    """Write the blank sheet; never overwrites scores already entered."""
    path = Path(path)
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEMPLATE_COLUMNS, restval="")
        writer.writeheader()
        writer.writerows({"case_no": number} for number in range(1, CASE_COUNT + 1))
    return path


def compute_agreement(path: Path | str) -> dict[str, object]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(TEMPLATE_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"calibration_columns_missing:{','.join(sorted(missing))}")
        rows = list(reader)
    parsed = [
        {
            column: _score(row[column], number, column)
            for column in TEMPLATE_COLUMNS
            if column.startswith(("rater1_", "rater2_", "judge_"))
            and not column.endswith("_note")
        }
        for number, row in enumerate(rows, start=1)
    ]
    human_vs_human = {
        name: _pair_stats([(row[f"rater1_{name}"], row[f"rater2_{name}"]) for row in parsed])
        for name in CRITERIA
    }
    judge_criteria = {}
    for name in JUDGE_CRITERIA:
        differences = [
            abs(judge - mean((first, second)))
            for judge, first, second in (
                (row[f"judge_{name}"], row[f"rater1_{name}"], row[f"rater2_{name}"])
                for row in parsed
            )
            if judge is not None and first is not None and second is not None
        ]
        judge_criteria[name] = {
            "n": len(differences),
            "mean_absolute_difference": mean(differences) if differences else None,
        }
    verdicts = []
    for row in parsed:
        cells = [row[f"{r}_{name}"] for r in ("rater1", "rater2") for name in JUDGE_CRITERIA]
        human = [value for value in cells if value is not None]
        judge = [v for v in (row[f"judge_{name}"] for name in JUDGE_CRITERIA) if v is not None]
        if len(human) == len(cells) and len(judge) == len(JUDGE_CRITERIA):
            verdicts.append((mean(human) >= PASS_MEAN) == (mean(judge) >= PASS_MEAN))
    complete = sum(all(value is not None for value in row.values()) for row in parsed)
    any_score = any(value is not None for row in parsed for value in row.values())
    return {
        "status": (
            "complete" if complete >= CASE_COUNT
            else "partial" if any_score else "not_available"
        ),
        "case_count": len(rows),
        "complete_case_count": complete,
        "human_vs_human": human_vs_human,
        "judge_vs_human": {
            "criteria": judge_criteria,
            "pass_fail": {
                "pass_mean": PASS_MEAN,
                "n": len(verdicts),
                "agreement": sum(verdicts) / len(verdicts) if verdicts else None,
            },
        },
    }


def _score(value: str | None, row: int, column: str) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    if text not in {str(score) for score in SCORES}:
        raise ValueError(f"calibration_score_invalid:row={row}:{column}")
    return int(text)


def _pair_stats(pairs: list[tuple[int | None, int | None]]) -> dict[str, object]:
    scored = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not scored:
        return {"n": 0, "exact_agreement": None, "weighted_kappa": None}
    first, second = zip(*scored)
    # Kappa is undefined when both raters used one identical score throughout.
    kappa = None
    if len(set(first) | set(second)) > 1:
        value = float(cohen_kappa_score(first, second, labels=list(SCORES), weights="quadratic"))
        kappa = value if math.isfinite(value) else None
    return {
        "n": len(scored),
        "exact_agreement": sum(a == b for a, b in scored) / len(scored),
        "weighted_kappa": kappa,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hiệu chỉnh LLM judge với điểm chấm tay")
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="Tạo phiếu chấm trống 30 brief")
    template.add_argument("--out", type=Path, required=True)
    agreement = commands.add_parser("agreement", help="Tính mức đồng thuận")
    agreement.add_argument("--sheet", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "template":
        print(f"Đã tạo phiếu chấm trống: {write_template(args.out)}")
        print("Hai người chấm độc lập, mỗi tiêu chí là số nguyên 1-5; ô chưa chấm để trống.")
    else:
        print(json.dumps(compute_agreement(args.sheet), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
