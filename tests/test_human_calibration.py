"""AI-06 tooling: blank 30-brief scoring sheet and agreement computation."""

from __future__ import annotations

import csv

import pytest

from learnguard.evaluation.human_calibration import (
    CRITERIA,
    TEMPLATE_COLUMNS,
    compute_agreement,
    write_template,
)


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_template_has_30_blank_rows(tmp_path):
    path = write_template(tmp_path / "sheet.csv")
    rows = _rows(path)
    assert len(rows) == 30
    assert all(not value for row in rows for key, value in row.items() if key != "case_no")
    with pytest.raises(FileExistsError):
        write_template(path)


def test_unscored_sheet_reports_not_available(tmp_path):
    result = compute_agreement(write_template(tmp_path / "sheet.csv"))
    assert result["status"] == "not_available"
    for item in result["human_vs_human"].values():
        assert item == {"n": 0, "exact_agreement": None, "weighted_kappa": None}
    assert result["judge_vs_human"]["pass_fail"]["agreement"] is None


def test_agreement_is_computed_only_from_filled_scores(tmp_path):
    path = write_template(tmp_path / "sheet.csv")
    rows = _rows(path)
    for row, (first, second, judge) in zip(rows, ((5, 5, 5), (2, 2, 4), (4, 3, 4))):
        for criterion in CRITERIA:
            row[f"rater1_{criterion}"] = first
            row[f"rater2_{criterion}"] = second
            if f"judge_{criterion}" in row:
                row[f"judge_{criterion}"] = judge
    _save(path, rows)
    result = compute_agreement(path)
    grounded = result["human_vs_human"]["grounded"]
    assert result["status"] == "partial"
    assert grounded["n"] == 3
    assert grounded["exact_agreement"] == pytest.approx(2 / 3)
    assert 0 < grounded["weighted_kappa"] < 1
    verdicts = result["judge_vs_human"]["pass_fail"]
    assert verdicts["n"] == 3
    # Means 5.0 / 2.0 / 3.5 against judge 5 / 4 / 4 at the 3.5 bar.
    assert verdicts["agreement"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", ["0", "6", "3.5", "good"])
def test_invalid_score_is_rejected(tmp_path, value):
    path = write_template(tmp_path / "sheet.csv")
    rows = _rows(path)
    rows[0]["rater1_grounded"] = value
    _save(path, rows)
    with pytest.raises(ValueError, match="calibration_score_invalid"):
        compute_agreement(path)
