"""Regression coverage for incomplete gates and fail-fast orchestration."""
import json
from unittest.mock import patch
import pytest
from learnguard.evaluation.scorecard import Scorecard, GateCheck, evaluate_exit_code, publish_evaluation_run
from learnguard.evaluation.llm_gate import _check_grounding
from learnguard.evaluation.db_reader import LlmStoreData, BriefRow
from learnguard.pipeline import LearnGuardPipeline, PipelineConfig, StageResult

def test_missing_evidence_is_not_success(tmp_path):
    card = Scorecard('empty', 'llm', checks=[GateCheck('store', 'store', 'skipped')])
    assert card.worst_status() == 'skipped'
    assert evaluate_exit_code([card]) == 2
    path = publish_evaluation_run(tmp_path, 'empty', [card])
    assert json.loads((path / 'success.json').read_text())['status'] == 'skipped'

def test_legacy_display_name_citations_use_canonical_raw_id():
    key = ('BBB', '2014B', 'student')
    brief = BriefRow(1, *key, 1, {}, [{'feature_name': 'Tên hiển thị', 'raw_feature_name': 'clicks'}])
    data = LlmStoreData(llm_calls=(), decisions=(), briefs=(brief,), top_signals={key: ('clicks',)})
    assert _check_grounding(data).status == 'pass'
    brief.citations[0]['raw_feature_name'] = 'invented_feature'
    assert _check_grounding(data).status == 'fail'

def test_raw_features_given_to_model_are_valid_evidence():
    key = ('BBB', '2014B', 'student')
    brief = BriefRow(1, *key, 1, {}, [{'feature_name': 'n_clicks'}])
    data = LlmStoreData(llm_calls=(), decisions=(), briefs=(brief,), top_signals={key: ()}, prediction_context={key: {'features': {'n_clicks': 0}}})
    assert _check_grounding(data).status == 'pass'

def test_pipeline_stops_before_training_when_gate_fails(tmp_path):
    pipeline = LearnGuardPipeline(PipelineConfig(tmp_path, tmp_path, run_id='fail-fast'))
    stages = []
    def stage(name):
        stages.append(name)
        return StageResult(name, 'fail' if name == 'quality_gate' else 'ok')
    with patch.object(pipeline, 'run_stage', side_effect=stage):
        report = pipeline.run()
    assert stages == ['ingestion', 'feature_snapshot', 'leakage_audit', 'quality_gate']
    assert report.status == 'fail'
    assert json.loads(report.report_path.read_text())['status'] == 'fail'
    with pytest.raises(FileExistsError): pipeline.run()
