"""Align planning with the real loader contract without touching completed trials."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_agent import simple_yaml
from research_agent.paths import project_root, competition_dir, trial_dir
from research_agent.trial_artifacts import read_trial_json
from research_agent.demo_one_cycle import prepare_workspace_trial_plan

slug, trial = 'ts-forecasting', 'trial_002'
state = json.loads((project_root() / 'runtime' / slug / 'auto_loop_state.json').read_text())
assert state['status'] == 'failed' and state['next_trial'] == trial
assert read_trial_json(trial_dir(slug, 'trial_001'), 'auto_loop_trial.json')['status'] == 'completed'
assert read_trial_json(trial_dir(slug, trial), 'auto_loop_trial.json').get('status') != 'completed'
folder = trial_dir(slug, trial)
backup = project_root() / 'runtime' / 'cohort_onboarding' / slug / ('failed_plan_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
backup.mkdir(parents=True, exist_ok=False)
for name in ['next_experiment.md', 'trial_plan.json', 'workspace_run.json', 'contract_coding_result.json']:
    if (folder / name).is_file():
        shutil.copy2(folder / name, backup / name)
path = competition_dir(slug) / 'execution_profile.yaml'
profile = simple_yaml.load(path)
assert profile['submission_hold'] and profile['kaggle_auto_submit'] is False
profile['feature_vector_key'] = 'numeric_features'
profile['model_execution_constraints'].append(
    'The authoritative MODEL INPUT schema is id, code, sub_code, sub_category, horizon, ts_index, numeric_features; train adds prediction and weight. fit() must read sample["prediction"], NEVER sample.get("y_target", 0). y_target and feature_a...feature_ch exist only in the physical parquet and are transformed by the locked loader. model.py MUST NOT read files or create another loader. This required contract correction overrides contradictory source-schema instructions in any old plan.')
simple_yaml.dump(profile, path)
result = prepare_workspace_trial_plan(slug, trial, source_trial_id='trial_001', allow_api=True, force_replan=True)
print(json.dumps({'competition': slug, 'trial': trial, 'replan_status': result.get('status'),
                  'previous_failure_preserved': str(backup), 'submission_hold': True}), flush=True)
