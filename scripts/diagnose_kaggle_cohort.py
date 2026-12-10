"""Read only the six cohort run states and the failed TS model source."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from register_kaggle_cohort import SPECS
from research_agent.paths import competition_dir, project_root, trial_dir
from research_agent.trial_artifacts import read_trial_json

for slug, *_ in SPECS:
    root = project_root() / 'runtime' / slug
    state = json.loads((root / 'auto_loop_state.json').read_text()) if (root / 'auto_loop_state.json').exists() else {}
    print(json.dumps({'competition': slug, 'runtime': {key: state.get(key) for key in ['status','phase','current_trial','next_trial','code_writer_attempt']}}), flush=True)
    for number in range(1, 4):
        folder = trial_dir(slug, f'trial_{number:03d}')
        run = read_trial_json(folder, 'workspace_run.json')
        if run and run.get('status') != 'completed':
            print(json.dumps({'competition': slug, 'trial': folder.name, 'run': run}), flush=True)
    if slug == 'ts-forecasting':
        code = project_root() / 'demo_workspaces' / slug / 'model.py'
        if code.exists():
            print('TS_MODEL_SOURCE\n' + code.read_text()[:18000], flush=True)
