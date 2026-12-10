"""Preserve the failed attempt and clarify the TS workspace's memory contract."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_agent import simple_yaml
from research_agent.paths import competition_dir, project_root, trial_dir
from research_agent.trial_artifacts import read_trial_json

slug = 'ts-forecasting'
folder = competition_dir(slug)
registration = json.loads((folder / 'cohort_registration.json').read_text())
assert registration['submission_hold'] and registration['verification_trial_limit'] == 3
state = json.loads((project_root() / 'runtime' / slug / 'auto_loop_state.json').read_text())
assert state.get('status') == 'failed', 'Do not repair a running or completed verification run'
assert read_trial_json(trial_dir(slug, 'trial_001'), 'auto_loop_trial.json').get('status') != 'completed'
timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
backup = project_root() / 'runtime' / 'cohort_onboarding' / slug / ('failed_attempt_' + timestamp)
backup.mkdir(parents=True, exist_ok=False)
workspace = project_root() / 'demo_workspaces' / slug
for name in ['workspace_run.json', 'auto_loop_trial.json', 'contract_coding_result.json']:
    record = read_trial_json(trial_dir(slug, 'trial_001'), name)
    if record:
        (backup / name).write_text(json.dumps(record, indent=2), encoding='utf-8')
shutil.copy2(workspace / 'model.py', backup / 'model.py')
shutil.copy2(workspace / 'data_loader.py', backup / 'data_loader.py')
shutil.copy2(Path(__file__).with_name('cohort_ts_loader.py'), workspace / 'data_loader.py')
constraints = [
    'There are 5,337,414 official train rows, and the worker has 16GiB RAM. Consume ALL training rows. Do not sample or truncate training or test.',
    'Each sample has numeric_features as a numpy float32 ndarray, not separate feature_a columns. np.stack numeric_features only in bounded batches (e.g. 8192 rows). Never expand every sample into a dictionary of individual feature columns or create a full-dataset DataFrame/matrix/copy.',
    'Use memory-bounded incremental numeric linear regression for the baseline (for example SGDRegressor.partial_fit and StandardScaler.partial_fit over all training batches). This replaces the infeasible full-data dense Ridge/OneHot implementation of the failed baseline attempt. Fit transforms on training samples only. Clip extreme/nonfinite feature values safely; use bounded prediction batches too.',
    'Labels are prediction (mapped from y_target). weight is a sample/scoring weight, NEVER a predictor. id is never a predictor. Chronological holdout is framework-controlled; never use held-out labels or aggregate test data. Return nonconstant finite predictions in id,prediction schema.',
    'Keep every subsequent trial memory-bounded too, with at most one primary change axis; do not reintroduce full-data expanded dictionaries, dense one-hot matrices, or batch-unbounded prediction.',
]
path = folder / 'execution_profile.yaml'
profile = simple_yaml.load(path)
assert profile['submission_hold'] and profile['kaggle_auto_submit'] is False
profile['model_execution_constraints'] = constraints
simple_yaml.dump(profile, path)
addition = '\n\n## Dataset execution constraints (failed baseline repair)\n\n' + '\n'.join('- ' + value for value in constraints) + '\n'
for path in [folder / 'overview.md', folder / 'data_notes.md', trial_dir(slug, 'trial_001') / 'next_experiment.md']:
    with path.open('a', encoding='utf-8') as handle:
        handle.write(addition)
print(json.dumps({'competition': slug, 'status': 'execution_constraints_clarified', 'failed_attempt_preserved': str(backup),
                  'submission_hold': True}), flush=True)
