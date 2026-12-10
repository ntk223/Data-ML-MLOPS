"""Single-profile inference boundary. JSON on stdin/stdout; no database writes.

Only server-selected, integrity-checked snapshot/model/preprocessor artifacts
are accepted. The request contains a pseudonymous key, never editable features.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from learnguard.data.loading import load_display_facts, load_snapshot_partitions
from learnguard.ml.model_interface import load_scoring_model
from learnguard.ml.preprocessing import _prepare_split
from learnguard.ml.scoring import (
    BatchScorer, PredictionStatus, STATS_FEATURE_COLUMNS, _features_json_values,
    _ledger_cutoff_day, _pseudonymous_key, _REVIEW_REASONS, _top_signals,
)


def score_one(request: dict, *, snapshot: str, model_dir: str, preprocessing_dir: str, training_snapshot: str | None = None) -> dict:
    if request['cutoff_day'] != 27 or _ledger_cutoff_day(Path(snapshot)) != 27 or _ledger_cutoff_day(Path(training_snapshot or snapshot)) != 27:
        raise ValueError('rescore_requires_day_27')
    threshold = float(request['threshold'])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('invalid_threshold')
    split = request['split']
    if split not in ('train', 'validation', 'holdout'):
        raise ValueError('invalid_split')
    partitions = load_snapshot_partitions(snapshot, (split,))
    frame = partitions.frame(split)
    candidates = frame.loc[
        (frame['code_module'] == request['code_module'])
        & (frame['code_presentation'] == request['code_presentation'])
    ]
    if candidates.empty:
        raise ValueError('rescore_profile_not_in_snapshot')
    matches = candidates.apply(lambda row: _pseudonymous_key(
        row['code_module'], row['code_presentation'], row['id_student']
    ) == request['student_key'], axis=1)
    selected = candidates.loc[matches]
    if len(selected) != 1:
        raise ValueError('rescore_profile_not_in_snapshot')
    prepared = _prepare_split(split, selected)
    model = load_scoring_model(model_dir, training_snapshot or snapshot, preprocessing_dir)
    matrix = model.transform(prepared.X)
    score = float(model.predict_positive_proba(prepared.X)[0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('invalid_model_probability')
    uncertainty = 1 - abs(2 * score - 1)
    insufficient = bool(prepared.X['insufficient_data'].iloc[0])
    status = BatchScorer().assign_review_state(
        score, threshold, uncertainty, 'insufficient_data' if insufficient else 'ok'
    )
    # Match batch semantics, including provisional/manual-review and hidden labels.
    explanations = model.explain_many(matrix) if hasattr(model, 'explain_many') else None
    signals = [asdict(signal) for signal in (
        _top_signals(explanations.feature_names, explanations.values[0])
        if explanations is not None else model.explain(matrix[0])
    )]
    stats = pd.concat([
        prepared.X.loc[:, STATS_FEATURE_COLUMNS],
        load_display_facts(snapshot, partitions.snapshot_version, prepared.keys),
    ], axis=1)
    return {
        **{key: request[key] for key in ('code_module', 'code_presentation', 'student_key', 'split')},
        'risk_score': score, 'predicted_label': None if status == PredictionStatus.INSUFFICIENT_DATA else int(score >= threshold),
        'threshold': threshold, 'uncertainty': uncertainty,
        'status': status.value, 'review_reason': _REVIEW_REASONS[status],
        'model_version': model.version, 'snapshot_version': partitions.snapshot_version,
        'cutoff_day': 27, 'top_signals_json': json.dumps(signals, ensure_ascii=False),
        'features_json': json.dumps(_features_json_values(stats.iloc[0]), allow_nan=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--training-snapshot')
    parser.add_argument('--preprocessing-dir', required=True)
    args = parser.parse_args()
    try:
        result = score_one(json.load(sys.stdin), snapshot=args.snapshot,
                           model_dir=args.model_dir, preprocessing_dir=args.preprocessing_dir, training_snapshot=args.training_snapshot)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        # Paths and raw student IDs must not cross the serving boundary.
        print(json.dumps({'error': 'rescore_inference_failed', 'type': type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
