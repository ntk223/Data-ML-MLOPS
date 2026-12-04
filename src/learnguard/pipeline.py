"""Reproducible, fail-fast local M1–M5 pipeline; never evaluates real holdout."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import uuid
from learnguard.settings import CUTOFF_DAY

PIPELINE_STAGES = ('ingestion', 'feature_snapshot', 'leakage_audit', 'quality_gate',
                   'training_evaluation', 'batch_scoring', 'prediction_batch_export')

@dataclass(frozen=True)
class PipelineConfig:
    data_dir: Path
    artifacts_dir: Path
    cutoff_day: int = CUTOFF_DAY
    run_id: str | None = None
    model_type: str = 'logistic'

@dataclass
class StageResult:
    stage: str
    status: str
    output_paths: list[Path] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)
    error: str | None = None

@dataclass
class PipelineReport:
    run_id: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    stages: list[StageResult] = field(default_factory=list)
    report_path: Path | None = None

class LearnGuardPipeline:
    def __init__(self, config: PipelineConfig):
        from learnguard.ml.preprocessing import _validate_run_id
        if config.cutoff_day != 27 or config.model_type not in {'logistic', 'xgboost'}:
            raise ValueError('pipeline_requires_day27_and_supported_model')
        self.config = config
        self.run_id = _validate_run_id(config.run_id or f'pipeline-{uuid.uuid4().hex[:12]}')
        self.root = Path(config.artifacts_dir) / 'pipeline-runs' / self.run_id
        self.snapshot = self.root / 'snapshot/snapshot.parquet'

    def run(self) -> PipelineReport:
        self.root.mkdir(parents=True, exist_ok=False)
        report = PipelineReport(self.run_id, 'running', datetime.now(timezone.utc))
        report.report_path = self.root / 'pipeline-report.json'
        try:
            for name in PIPELINE_STAGES:
                try:
                    result = self.run_stage(name)
                except Exception as exc:
                    result = StageResult(name, 'fail', error=f'{type(exc).__name__}: {exc}')
                report.stages.append(result)
                if result.status != 'ok':
                    report.status = 'fail'
                    break
            else:
                report.status = 'ok'
        finally:
            report.finished_at = datetime.now(timezone.utc)
            temporary = self.root / '.pipeline-report.tmp'
            temporary.write_text(json.dumps(asdict(report), indent=2, default=str) + '\n')
            os.replace(temporary, report.report_path)
        return report

    def run_stage(self, stage_name: str) -> StageResult:
        if stage_name == 'ingestion':
            from learnguard.data.ingestion import ingest_oulad
            result = ingest_oulad(Path(self.config.data_dir), self.root / 'ingestion')
            return StageResult(stage_name, result.status, [self.root / 'ingestion'])
        if stage_name == 'feature_snapshot':
            from learnguard.data.features import build_feature_snapshot
            result = build_feature_snapshot(self.root / 'ingestion', self.snapshot)
            return StageResult(stage_name, 'ok', [self.snapshot], {'snapshot_version': result.snapshot_version})
        if stage_name == 'leakage_audit':
            from learnguard.data.leakage import audit_snapshot
            result = audit_snapshot(self.snapshot, self.root / 'ingestion', 27)
            return StageResult(stage_name, result.status, summary=asdict(result))
        if stage_name == 'quality_gate':
            from learnguard.data.quality import validate_snapshot
            from learnguard.evaluation.data_gate import run_data_gate
            result = validate_snapshot(self.snapshot)
            card = run_data_gate(self.snapshot, None, self.run_id)
            return StageResult(stage_name, 'ok' if result.status == 'ok' and not card.has_failure() else 'fail',
                               summary={'quality': asdict(result), 'data_gate': card.to_dict()})
        if stage_name == 'training_evaluation':
            from learnguard.ml.preprocessing import build_preprocessing_artifact
            from learnguard.evaluation.ml_gate import run_ml_gate
            from learnguard.evaluation.scorecard import publish_evaluation_run
            build_preprocessing_artifact(self.snapshot, self.root, self.run_id)
            self.preprocessor = self.root / 'preprocessing-runs' / self.run_id
            if self.config.model_type == 'xgboost':
                from learnguard.ml.xgboost_training import train_xgboost_model
                train_xgboost_model(self.snapshot, self.preprocessor, self.root, self.run_id)
            else:
                from learnguard.ml.training import train_logistic_baseline
                train_logistic_baseline(self.snapshot, self.preprocessor, self.root, self.run_id)
            self.model = self.root / 'model-runs' / self.run_id
            card = run_ml_gate(self.model, self.preprocessor, self.snapshot, self.run_id)
            path = publish_evaluation_run(self.root, self.run_id, [card])
            return StageResult(stage_name, 'fail' if card.has_failure() else 'ok', [path], card.to_dict())
        if stage_name == 'batch_scoring':
            from learnguard.data.loading import load_snapshot_partitions
            from learnguard.ml.preprocessing import _prepare_split
            from learnguard.ml.model_interface import load_scoring_model
            from learnguard.ml.scoring import score_snapshot
            import numpy as np
            prepared = _prepare_split('validation', load_snapshot_partitions(self.snapshot, ('validation',)).frame('validation'))
            scores = load_scoring_model(self.model, self.snapshot, self.preprocessor).predict_positive_proba(prepared.X)
            threshold = float(np.sort(scores)[-max(1, math.ceil(len(scores) * .2))])
            output = self.root / 'prediction-batches' / self.run_id / 'predictions.parquet'
            score_snapshot(self.snapshot, self.model, self.preprocessor, output, threshold, self.run_id, splits=('validation',))
            return StageResult(stage_name, 'ok', [output], {'threshold': threshold, 'scope': 'validation demo; no DB writes; not a production release'})
        if stage_name == 'prediction_batch_export':
            from learnguard.ml.contracts import load_prediction_batch_manifest
            path = self.root / 'prediction-batches' / self.run_id / 'manifest.json'
            manifest = load_prediction_batch_manifest(path)
            return StageResult(stage_name, 'ok', [path], {'row_count': manifest.row_count})
        raise ValueError(f'unknown_pipeline_stage:{stage_name}')

def run_pipeline(data_dir: Path, artifacts_dir: Path, cutoff_day: int = CUTOFF_DAY) -> PipelineReport:
    return LearnGuardPipeline(PipelineConfig(data_dir, artifacts_dir, cutoff_day)).run()

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--artifacts-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--model', choices=['logistic', 'xgboost'], default='logistic')
    args = parser.parse_args()
    report = LearnGuardPipeline(PipelineConfig(args.data_dir, args.artifacts_dir, run_id=args.run_id, model_type=args.model)).run()
    print(json.dumps(asdict(report), default=str, indent=2))
    return 0 if report.status == 'ok' else 1

if __name__ == '__main__':
    raise SystemExit(main())
