"""Single-profile inference preserves the batch contract and cutoff."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import pytest
from learnguard.ml.rescore import score_one
from learnguard.ml.scoring import _pseudonymous_key

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / 'ml-data/artifacts/feature_snapshot_m2/snapshot.parquet'
MODEL = ROOT / 'evaluation-2026-11-30/model-runs/audit-xgb'
PREPROCESSOR = ROOT / 'ml-data/artifacts/preprocessing-runs/local-pre-v1'
pytestmark = pytest.mark.skipif(not (MODEL / 'model.manifest.json').is_file(), reason='local published artifacts absent')


def request():
    row = pd.read_parquet(SNAPSHOT).query("split == 'validation'").iloc[0]
    return {'code_module': str(row.code_module), 'code_presentation': str(row.code_presentation),
            'student_key': _pseudonymous_key(row.code_module, row.code_presentation, row.id_student),
            'cutoff_day': 27, 'split': 'validation', 'threshold': .5}


def score(body):
    return score_one(body, snapshot=str(SNAPSHOT), model_dir=str(MODEL), preprocessing_dir=str(PREPROCESSOR), training_snapshot=str(SNAPSHOT))


def test_real_model_inference_is_deterministic_and_pseudonymous():
    body = request()
    first, second = score(body), score(body)
    assert first == second
    assert 0 <= first['risk_score'] <= 1
    assert first['predicted_label'] == int(first['risk_score'] >= .5)
    assert first['model_version'].startswith('xgb-')
    assert first['cutoff_day'] == 27
    assert 'id_student' not in json.dumps(first)
    assert len(json.loads(first['top_signals_json'])) <= 5
    assert 'gender' not in json.loads(first['features_json'])


def test_rejects_wrong_cutoff_and_missing_profile():
    body = request()
    with pytest.raises(ValueError, match='day_27'): score({**body, 'cutoff_day': 41})
    with pytest.raises(ValueError, match='not_in_snapshot'): score({**body, 'student_key': '0000000000000000'})
    with pytest.raises(ValueError, match='invalid_threshold'): score({**body, 'threshold': float('nan')})


def test_updated_serving_features_use_original_model_without_refitting():
    body = request()
    original = score(body)
    frame = pd.read_parquet(SNAPSHOT).query("split == 'validation'").copy()
    frame['n_clicks_before_cutoff'] = 999999
    changed = SimpleNamespace(frame=lambda split: frame, snapshot_version='serving-snapshot-updated')
    with patch('learnguard.ml.rescore.load_snapshot_partitions', return_value=changed):
        updated = score(body)
    assert updated['snapshot_version'] == 'serving-snapshot-updated'
    assert updated['model_version'] == original['model_version']
    assert json.loads(updated['features_json'])['n_clicks_before_cutoff'] == 999999
    assert updated['risk_score'] != original['risk_score']
