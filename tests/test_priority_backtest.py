"""Backtest that decides whether trend should enter the priority ranking."""

import numpy as np
import pandas as pd
import pytest

from learnguard.evaluation.priority_backtest import (
    add_trend_features,
    decide,
    main,
    rank_order,
    student_partition,
    weighted_top_k,
    wilson_interval,
)
from tests.test_trajectory import synthetic_tables, write_tables


def test_partition_is_by_student_and_stable():
    ids = np.arange(5000)
    first = student_partition(ids)
    assert list(first) == list(student_partition(ids))
    shares = pd.Series(first).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.03)
    assert shares["validation"] == pytest.approx(0.2, abs=0.03)
    assert shares["test"] == pytest.approx(0.2, abs=0.03)


def test_trend_uses_only_earlier_scored_points():
    points = pd.DataFrame({
        "student": ["a", "a", "a", "b"],
        "cutoff_day": [13, 41, 55, 41],
        "score": [0.2, 0.5, 0.9, 0.7],
    })
    result = add_trend_features(points, ["student"]).set_index(["student", "cutoff_day"])
    assert result.loc[("a", 55), "delta_prev"] == pytest.approx(0.4)
    assert result.loc[("a", 55), "delta_first"] == pytest.approx(0.7)
    assert result.loc[("a", 41), "delta_prev"] == pytest.approx(0.3)
    # slope is per 14-day step: points at steps 0, 2, 3
    assert result.loc[("a", 55), "slope"] == pytest.approx(
        np.polyfit([0, 2, 3], [0.2, 0.5, 0.9], 1)[0])
    assert np.isnan(result.loc[("a", 13), "delta_prev"])
    assert np.isnan(result.loc[("b", 41), "delta_prev"])


def test_weighted_top_k_matches_plain_top_k_and_weights_copies():
    labels = np.array([1, 0, 1, 1])  # already in rank order
    precision, recall = weighted_top_k(labels, np.ones(4), 2)
    assert (precision, recall) == (0.5, pytest.approx(1 / 3))
    # the first row drawn twice fills both places
    assert weighted_top_k(labels, np.array([2, 1, 1, 0]), 2)[0] == 1.0
    assert weighted_top_k(labels, np.ones(4), 50)[0] == 0.75
    assert np.isnan(weighted_top_k(np.zeros(3), np.ones(3), 2)[1])


def test_rank_rules():
    group = pd.DataFrame({
        "key": ["a", "b", "c", "d"],
        "score": [0.90, 0.90, 0.95, 0.80],
        "delta_prev": [0.0, 0.2, -0.2, 0.3],
        "combined": [0.1, 0.2, 0.3, 0.4],
    })
    keys = group["key"].to_numpy()
    assert list(keys[rank_order(group, "score_only")]) == ["c", "a", "b", "d"]
    assert list(keys[rank_order(group, "tie_trend")]) == ["c", "b", "a", "d"]
    # 0.90 and 0.95 share the band [0.90, 1.0]; rising goes first inside it
    assert list(keys[rank_order(group, "band_rising")]) == ["b", "c", "a", "d"]
    assert list(keys[rank_order(group, "combined")]) == ["d", "c", "b", "a"]


def test_wilson_interval():
    low, high = wilson_interval(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    assert wilson_interval(0, 0) == (None, None)


def test_decision_needs_validation_and_test():
    def effect(low):
        return {"difference": low + 0.01, "ci_low": low, "ci_high": low + 0.02}

    assert decide({"tie_trend": effect(0.01)}, {"tie_trend": effect(0.005)}) == "tie_trend"
    assert decide({"tie_trend": effect(0.01)}, {"tie_trend": effect(-0.001)}) == "score_only"
    assert decide({"tie_trend": effect(0.0)}, {"tie_trend": effect(0.5)}) == "score_only"
    # chosen on validation only: the larger validation effect is the one confirmed
    assert decide(
        {"tie_trend": effect(0.01), "combined": effect(0.05)},
        {"tie_trend": effect(0.2), "combined": effect(-0.1)},
    ) == "score_only"


def test_missing_data_is_reported_as_not_available(tmp_path):
    doc = tmp_path / "doc.md"
    code = main(["--processed-dir", str(tmp_path / "none"), "--work-dir",
                 str(tmp_path / "work"), "--doc", str(doc)])
    assert code == 1
    assert "not available" in doc.read_text()


def test_end_to_end_is_reproducible_and_never_reads_holdout(tmp_path):
    tables = synthetic_tables(150)
    processed = write_tables(tmp_path / "processed", tables)
    outputs = []
    for name in ("one", "two"):
        doc = tmp_path / f"{name}.md"
        assert main(["--processed-dir", str(processed), "--work-dir",
                     str(tmp_path / name), "--doc", str(doc), "--bootstrap", "50"]) == 0
        outputs.append((tmp_path / name / "priority_backtest.json").read_text())
        text = doc.read_text()
        assert "Decision" in text and "2014J" in text
    assert outputs[0] == outputs[1]
    population = pd.read_parquet(tmp_path / "one" / "points.parquet")
    assert "2014J" not in set(population["code_presentation"])
    assert population.groupby("id_student")["partition"].nunique().eq(1).all()
