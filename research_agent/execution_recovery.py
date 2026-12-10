"""Persist interrupted evidence after the owning loop process is confirmed dead."""
import json
import re
from .paths import trial_dir


def close_abandoned_observation(loop):
    from execution_core.observation import atomic_json, now
    experiment=loop.get('competition')
    trial=loop.get('current_trial') or loop.get('next_trial')
    if not experiment or not re.fullmatch(r'trial_\d+', str(trial or '')):return
    if not re.fullmatch(r'[A-Za-z0-9_-]+',str(experiment)):return
    folder=trial_dir(experiment,trial)
    from .workflow_progress import record_transition
    from .cli_app import process_is_running
    try:workflow=json.loads((folder/'internal/workflow_progress.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):workflow={}
    if not workflow.get('owner_pid') or not process_is_running(int(workflow['owner_pid'])):
        record_transition({}, {**loop,'current_trial':trial,'status':'failed'})
    path=folder/'internal/execution_observation.json'
    try:record=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return
    if record.get('status')!='running' or record.get('competition')!=experiment or record.get('trial_id')!=trial:return
    attempt=str(record.get('attempt_id') or '')
    if not re.fullmatch(r'[a-f0-9]{12,32}',attempt):return
    from .cli_app import process_is_running
    if record.get('owner_pid') and process_is_running(int(record['owner_pid'])):return
    stamp=now(); reason='실행 프로세스가 종료되었습니다: '+str(loop.get('error') or 'process_not_running')
    sequence=record.get('last_event',{}).get('sequence',0)+1
    event={'schema_version':1,'competition':experiment,'trial_id':trial,'attempt_id':attempt,
           'sequence':sequence,'time':stamp,'kind':'attempt_interrupted','status':'interrupted',
           'stage':'execution','source':'process_recovery','details':{'error':reason}}
    for task in record.get('tasks',[]):
        if task['status'] in {'started','running'}:
            task.update(status='interrupted',finished_at=stamp,updated_at=stamp)
            task.setdefault('observed',{})['error']=reason
    record.update(status='interrupted',finished_at=stamp,last_event=event)
    journal=folder/'internal/execution/events.jsonl'
    journal.parent.mkdir(parents=True,exist_ok=True)
    with journal.open('a',encoding='utf-8') as stream:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
    atomic_json(folder/'internal/execution'/attempt/'summary.json',record)
    atomic_json(path,record)
