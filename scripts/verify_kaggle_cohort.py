"""Bounded real-agent verification with Kaggle uploads disabled."""
import argparse
import csv
import json
import math
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.register_kaggle_cohort import SPECS, audit_submissions
from research_agent.paths import competition_dir, project_root, trial_dir
from research_agent.submission_policy import submission_is_held, automatic_submission_allowed
from research_agent.trial_artifacts import read_trial_json


def verify_snapshot(snapshot, template, target):
    if not snapshot.is_file():
        return {'status': 'missing'}
    with snapshot.open(newline='', encoding='utf-8') as actual_file, template.open(newline='', encoding='utf-8') as template_file:
        actual, expected = csv.DictReader(actual_file), csv.DictReader(template_file)
        if actual.fieldnames != ['id', target] or actual.fieldnames != expected.fieldnames:
            raise ValueError('Prediction schema differs from official submission template')
        count = 0
        for reference in expected:
            prediction = next(actual, None)
            if prediction is None or prediction['id'] != reference['id']:
                raise ValueError('Prediction IDs/order differ from official test IDs')
            value = prediction[target]
            if target == 'Irrigation_Need':
                if value not in {'Low', 'Medium', 'High'}:
                    raise ValueError('Invalid irrigation class label')
            else:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError('Nonfinite prediction')
                if target == 'Calories' and number < 0:
                    raise ValueError('Negative calorie prediction')
                if target in {'loan_paid_back', 'accident_risk'} and not 0 <= number <= 1:
                    raise ValueError('Prediction outside [0,1]')
            count += 1
        if next(actual, None) is not None:
            raise ValueError('Prediction has extra rows')
    return {'status': 'valid', 'rows': count, 'exact_template_ids': True}


def audit():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    for slug, title, target, metric, objective, description in SPECS:
        registration = json.loads((competition_dir(slug) / 'cohort_registration.json').read_text())
        current = audit_submissions(api, slug)
        new_refs = sorted(set(current['refs']) - set(registration['submission_baseline']['refs']))
        result = {'competition': slug, 'submission_hold': submission_is_held(slug),
                  'new_submission_count': len(new_refs), 'remote': current, 'trials': []}
        for number in range(1, 5):
            directory = trial_dir(slug, f'trial_{number:03d}')
            def read(name):
                return read_trial_json(directory, name)
            metrics = read('metrics.json')
            run = read('auto_loop_trial.json')
            execution = read('workspace_run.json').get('trial') or {}
            snapshot = verify_snapshot(directory / 'submission.csv',
                                       project_root() / 'demo_workspaces' / slug / 'data' / 'sample_submission.csv', target)
            rows = registration['row_counts']
            full_train = execution.get('n_train', 0) + execution.get('holdout_count', 0)
            if run.get('status') == 'completed':
                score = metrics.get('cv_score')
                if not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError('Completed trial lacks finite framework CV score')
                if full_train != rows['train']['rows'] or execution.get('n_test') != rows['test']['rows']:
                    raise ValueError('Trial did not consume the full official dataset')
                if snapshot.get('rows') != rows['test']['rows']:
                    raise ValueError('Completed trial lacks a complete prediction snapshot')
                if slug == 'ts-forecasting' and execution.get('split', {}).get('strategy') != 'chronological':
                    raise ValueError('Time series trial did not use chronological validation')
            result['trials'].append({'trial_id': directory.name, 'status': run.get('status'),
                                     'score': metrics.get('local_score', metrics.get('cv_score')),
                                     'prediction_snapshot': snapshot, 'full_train_rows': full_train,
                                     'test_rows': execution.get('n_test'),
                                     'next_plan_exists': (directory / 'next_experiment.md').is_file()})
        result['verified_complete'] = (all(row['status'] == 'completed' for row in result['trials'][:3])
                                       and result['trials'][3]['status'] is None
                                       and result['trials'][3]['next_plan_exists'] and not new_refs)
        (competition_dir(slug) / 'cohort_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)
        if new_refs:
            raise RuntimeError('Unexpected new Kaggle submissions detected')


def run(slug, start_trial):
    if slug not in {spec[0] for spec in SPECS}:
        raise ValueError('Not one of the six authorized competitions')
    if start_trial not in {'trial_001', 'trial_002', 'trial_003'}:
        raise ValueError('Only the first three trials are authorized')
    if not submission_is_held(slug) or automatic_submission_allowed(slug):
        raise ValueError('Submission hold must be closed before verification')
    first = int(start_trial[-3:])
    for number in range(first, 4):
        path = trial_dir(slug, f'trial_{number:03d}') / 'auto_loop_trial.json'
        if path.exists() and json.loads(path.read_text()).get('status') == 'completed':
            raise ValueError('Refusing to rerun a completed verification trial')
    # The ordinary worker loads keys before this entry point. Remove Kaggle
    # credentials for the validation run while leaving the LLM credentials intact.
    for key in ['KAGGLE_KEY', 'KAGGLE_USERNAME', 'KAGGLE_API_TOKEN']:
        os.environ.pop(key, None)
    os.environ['KAGGLE_CONFIG_DIR'] = '/tmp/cohort-no-kaggle-credentials'
    os.environ['RESEARCH_AGENT_RUNTIME_DIR'] = str(project_root() / 'runtime' / slug)
    os.environ['OMP_NUM_THREADS'] = '2' if slug != 'ts-forecasting' else '4'
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS']
    os.environ['MKL_NUM_THREADS'] = os.environ['OMP_NUM_THREADS']
    sys.argv = ['generic_workspace_auto_loop.py', '--competition', slug, '--start-trial', start_trial,
                '--max-trials', str(4-first), '--code-writer', '--allow-api']
    runpy.run_path(str(Path(__file__).with_name('generic_workspace_auto_loop.py')), run_name='__main__')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--competition')
    parser.add_argument('--start-trial', default='trial_001')
    args = parser.parse_args()
    audit() if args.audit else run(args.competition, args.start_trial)
