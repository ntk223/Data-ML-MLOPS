"""Advisor feedback and observations must not become model inputs or labels."""

import pandas as pd

from learnguard.data.loading import MODEL_FEATURE_COLUMNS, SnapshotSplits
from learnguard.ml.preprocessing import PREPROCESSING_INPUT_COLUMNS


def test_feedback_and_observations_do_not_change_training_inputs_or_labels():
    row = {column: 0 for column in MODEL_FEATURE_COLUMNS}
    row["label"] = 1
    clean = pd.DataFrame([row])
    contaminated = clean.assign(
        verdict="disagree", reason_code="not_at_risk", needs_support="no",
        main_barrier="work", support_given="reminder",
    )
    assert not (set(contaminated.columns) - set(clean.columns)) & set(PREPROCESSING_INPUT_COLUMNS)
    baseline_x, baseline_y = SnapshotSplits("v", clean, clean, clean).x_y("train")
    actual_x, actual_y = SnapshotSplits("v", contaminated, contaminated, contaminated).x_y("train")
    pd.testing.assert_frame_equal(actual_x, baseline_x)
    pd.testing.assert_series_equal(actual_y, baseline_y)
