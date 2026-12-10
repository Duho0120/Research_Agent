"""Register only the six requested competitions, with uploads held closed."""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent import simple_yaml
from research_agent.paths import project_root, competition_dir, competition_memory_dir
from research_agent.workspace_preparer import prepare_workspace
from research_agent.execution_profile import validate_execution_profile
from research_agent.container_execution import validate_container_execution_profile
from research_agent.local_auth import LocalAuthStore
from research_agent.state_db_sync import sync_state_db

SPECS = [
    ('ts-forecasting', 'Hedge fund - Time series forecasting', 'prediction', 'weighted_rmse_score', 'maximize',
     'Forecast anonymized financial returns y_target using numeric signals and instrument/category context. No external data or future information; train-only transformations, no test-set aggregates.'),
    ('playground-series-s6e1', 'Predicting Student Test Scores', 'exam_score', 'rmse', 'minimize',
     'Predict exam scores from study habits, attendance, sleep, demographics, and learning conditions. Mixed categorical/numeric regression; fit preprocessing on train only.'),
    ('playground-series-s6e4', 'Predicting Irrigation Need', 'Irrigation_Need', 'balanced_accuracy', 'maximize',
     'Predict Low/Medium/High irrigation need from soil, weather, crop growth, and irrigation conditions. Return original string class names, not probabilities; evaluate macro class recall.'),
    ('playground-series-s5e5', 'Predict Calorie Expenditure', 'Calories', 'rmsle', 'minimize',
     'Predict nonnegative calorie expenditure from sex, age, height, weight, duration, heart rate, and body temperature. RMSLE is measured on original-scale nonnegative predictions; log target modeling must invert its predictions.'),
    ('playground-series-s5e10', 'Predicting Road Accident Risk', 'accident_risk', 'rmse', 'minimize',
     'Predict continuous accident risk from road geometry, speed, lighting, weather, calendar, and reported accidents. Regression target in [0,1], not a binary classification probability score.'),
    ('playground-series-s5e11', 'Predicting Loan Payback', 'loan_paid_back', 'roc_auc', 'maximize',
     'Predict loan repayment probability from income, debt ratio, credit score, loan terms, employment, purpose, and grade. Output positive-class probability, not thresholded labels.'),
]


def audit_submissions(api, slug):
    response = api.competition_submissions(slug, page_size=1000)
    rows = getattr(response, 'submissions', response)
    refs = sorted(str(getattr(row, 'ref', getattr(row, 'id', ''))) for row in rows)
    if any(not ref for ref in refs):
        raise ValueError('Submission audit could not obtain stable references')
    return {'checked_at': datetime.now(timezone.utc).isoformat(), 'count': len(refs), 'refs': refs}


def main():
    import pandas as pd
    import pyarrow.parquet as pq
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    root = project_root()
    # Resume only registrations carrying this operator's explicit cohort marker.
    for slug, *_ in SPECS:
        if competition_dir(slug).exists() and not (competition_dir(slug) / 'cohort_registration.json').exists():
            raise FileExistsError('Existing competition must be reviewed: ' + slug)
    for slug, title, target, metric, objective, description in SPECS:
        marker = competition_dir(slug) / 'cohort_registration.json'
        if marker.exists():
            existing = simple_yaml.load(marker.with_name('execution_profile.yaml'))
            if not existing.get('submission_hold'):
                raise ValueError('Existing cohort registration is not held')
            if slug == 'ts-forecasting' and not existing.get('source_target_column'):
                existing['source_target_column'] = 'y_target'
                simple_yaml.dump(existing, marker.with_name('execution_profile.yaml'))
            LocalAuthStore(root / 'auth.sqlite3').assign_experiment(2, slug)
            sync_state_db(slug)
            print(json.dumps({'competition': slug, 'status': 'registration_resumed'}), flush=True)
            continue
        staging = root / 'runtime' / 'cohort_onboarding' / slug
        inspection = json.loads((staging / 'inspection.json').read_text())
        workspace = root / 'demo_workspaces' / slug
        data = workspace / 'data'
        data.mkdir(parents=True, exist_ok=True)
        names = ['train.parquet', 'test.parquet'] if slug == 'ts-forecasting' else ['train.csv', 'test.csv', 'sample_submission.csv']
        for name in names:
            source, destination = staging / name, data / name
            if destination.exists():
                raise FileExistsError(str(destination))
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        audit = audit_submissions(api, slug)
        stats = {}
        if slug == 'ts-forecasting':
            for split in ['train', 'test']:
                frame = pd.read_parquet(data / (split + '.parquet'), columns=['ts_index'])
                stats[split] = {'rows': len(frame), 'time_min': int(frame.ts_index.min()), 'time_max': int(frame.ts_index.max())}
            if stats['train']['time_max'] >= stats['test']['time_min']:
                raise ValueError('Train/test periods overlap; sequential inference needs separate review')
            ids = pd.read_parquet(data / 'test.parquet', columns=['id'])
            ids['prediction'] = 0.0
            ids.to_csv(data / 'sample_submission.csv', index=False)
            provenance = 'Generated from official test.parquet IDs and official id,prediction schema; not a downloaded sample.'
            loader = 'cohort_ts_loader.py'
        else:
            for split in ['train', 'test']:
                stats[split] = {'rows': sum(len(frame) for frame in pd.read_csv(data / (split + '.csv'), usecols=['id'], chunksize=100000))}
            provenance = 'Downloaded official sample_submission.csv.'
            loader = 'cohort_csv_loader.py'
        (workspace / 'dataset_contract.json').write_text(json.dumps({'target': target, 'metric': metric, 'objective': objective}), encoding='utf-8')
        shutil.copy2(Path(__file__).with_name(loader), workspace / 'data_loader.py')
        prepare_workspace(slug, source_path=str(workspace), topic=title, platform='kaggle',
                          metric=metric, objective=objective, create_workspace=True,
                          target_column=target, id_column='id', required_data_files=names)
        folder = competition_dir(slug)
        profile_path = folder / 'execution_profile.yaml'
        profile = simple_yaml.load(profile_path)
        profile.update({'kaggle_auto_submit': False, 'submission_hold': True,
                        'kaggle_competition_slug': slug, 'metric': metric, 'objective': objective,
                        'target_column': target, 'id_column': 'id', 'submission_template': 'sample_submission.csv'})
        if slug == 'ts-forecasting':
            profile.update({'split_strategy': 'chronological', 'time_key': 'ts_index', 'metric_context_keys': ['weight'],
                            'source_target_column': 'y_target'})
        simple_yaml.dump(profile, profile_path)
        container_path = folder / 'container_execution.yaml'
        container = simple_yaml.load(container_path)
        container['submission_mode'] = 'selective'
        container['resources'] = {'cpu': 4096, 'memory': 16384} if slug == 'ts-forecasting' else {'cpu': 2048, 'memory': 8192}
        simple_yaml.dump(container, container_path)
        url = 'https://www.kaggle.com/competitions/' + slug
        constraints = ('Use all official rows; no subsampling for these verification trials. Never upload or call Kaggle submission APIs. '
                       'Only model.py is editable; data_loader.py and official data are locked. Use vectorized predict_batch for efficient inference.')
        if slug == 'ts-forecasting':
            constraints += (' Samples store float32 feature_* values in numeric_features (numpy vector, same column order in both splits), '
                            'with code/sub_code/sub_category/horizon/ts_index as separate keys. Stack vectors in float32; never create millions of dicts for individual features. '
                            'Prediction target is named prediction (maps to y_target). weight is scoring/training weight only, never an input feature; prediction is never an input feature. '
                            'Chronological validation is controlled by the framework; no random split or test aggregation. Keep runtime/memory feasible for 5.34M rows and 16GiB. '
                            'Official score = sqrt(1 - clip(sum(weight*(target-prediction)^2)/sum(weight*target^2),0,1)).')
        (folder / 'overview.md').write_text(f'# {title}\n\nSource: {url}\nData: {url}/data\nRules: {url}/rules\n\n{description}\n\n{constraints}\n', encoding='utf-8')
        (folder / 'metric.md').write_text(f'# Metric\n\n- name: {metric}\n- objective: {objective}\n- target: {target}\n- id: id\n\n{description}\n\n{constraints}\n', encoding='utf-8')
        (folder / 'data_notes.md').write_text(f'# Official data\n\n{json.dumps(stats, indent=2)}\n\n{provenance}\n\n{constraints}\n', encoding='utf-8')
        (competition_memory_dir(slug) / 'rules.md').write_text('# Verification constraints\n\n' + constraints + '\n', encoding='utf-8')
        record = {'competition': slug, 'title': title, 'url': url, 'inspection': inspection,
                  'row_counts': stats, 'template_provenance': provenance,
                  'submission_baseline': audit, 'submission_hold': True, 'verification_trial_limit': 3,
                  'execution_validation': validate_execution_profile(slug),
                  'container_validation': validate_container_execution_profile(slug)}
        (folder / 'cohort_registration.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        if record['execution_validation']['status'] != 'ready' or record['container_validation']['status'] != 'ready':
            raise ValueError('Registered profile is blocked: ' + slug)
        LocalAuthStore(root / 'auth.sqlite3').assign_experiment(2, slug)
        sync_state_db(slug)
        print(json.dumps({'competition': slug, 'status': 'registered', 'metric': metric,
                          'row_counts': stats, 'submission_hold': True, 'remote_submission_count': audit['count']}), flush=True)


if __name__ == '__main__':
    main()
