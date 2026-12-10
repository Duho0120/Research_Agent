"""Personal run entry points are backed by actual results, never folder numbers."""
import math
import re
from .paths import experiment_dir
from .cli_app import load_json
from .trial_artifacts import read_trial_json


def resolve_personal_start(experiment, loop):
    from .personal_experiment import load_registration
    if not load_registration(experiment):return None
    folders=sorted((p for p in experiment_dir(experiment).glob('trial_*') if re.fullmatch(r'trial_\d+',p.name)),key=lambda p:int(p.name[6:]))
    completed=[];plans=[]
    for folder in folders:
        score=load_json(folder/'metrics.json').get('cv_score')
        if isinstance(score,(int,float)) and not isinstance(score,bool) and math.isfinite(score):completed.append(folder.name)
        elif read_trial_json(folder,'demo_experiment_plan.json').get('status')=='ready':plans.append(folder.name)
    pointer=str(loop.get('current_trial') or loop.get('next_trial') or '')
    if re.fullmatch(r'trial_\d+',pointer):
        folder=experiment_dir(experiment)/pointer
        # Genuine failed executions can be retried. A frozen preparation context
        # or a next-gate error alone does not establish an executed trial.
        if pointer not in completed and (read_trial_json(folder,'workspace_run.json') or (folder/'internal/execution_observation.json').is_file()):return pointer
    last=int(completed[-1][6:]) if completed else 0
    pending=[name for name in plans if int(name[6:])>last]
    return pending[0] if pending else f'trial_{last+1:03}'
