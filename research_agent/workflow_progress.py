"""Durable outer-loop tasks, including planning/coding before core execution."""
from copy import deepcopy
from datetime import datetime
import json
import os
import re
from uuid import uuid4
from execution_core.observation import atomic_json, now
from .paths import trial_dir

PHASES={'planning':'회차 계획 확인·작성','revising_plan':'회차 계획 갱신','planning_next':'다음 회차 계획 작성',
        'checking_execution_environment':'실행 환경 점검',
        'investigating_failure':'오류 원인 조사','recovering_failure':'오류 복구·재검증',
        'validating_profile':'실행 조건·데이터 준비','coding':'회차 코드 작업 준비','writing_model':'모델 코드 작성',
        'initializing_data_loader':'데이터 로더 준비','executing':'학습·평가 파이프라인 실행',
        'validating_execution_facts':'실행 결과 검증','analyzing_result':'결과 분석','organizing_artifacts':'결과 정리'}
ACTIVE={'running','starting','resuming'}


def code_evidence(experiment, phase):
    """Capture the file that exists at the phase boundary, not a future plan."""
    from pathlib import Path
    from .execution_profile import load_execution_profile, contract_data_dir
    from execution_core.progress_metadata import model_names_from_source
    import hashlib
    try:
        profile=load_execution_profile(experiment)
        root=Path(profile['project_root'])
        if phase=='writing_model':
            path=root/'model.py'
            source=path.read_bytes()
            return {'code_models':model_names_from_source(source.decode('utf-8-sig')),
                    'source_sha256':hashlib.sha256(source).hexdigest()}
        if phase=='initializing_data_loader':
            manifest=json.loads((contract_data_dir(profile)/'manifest.json').read_text(encoding='utf-8'))
            result={'input_features':manifest['feature_columns']}
            if manifest.get('layout')=='skeleton':
                result.update(window_size=manifest['window_size'],stride=manifest['step_size'])
            return result
    except (OSError,ValueError,KeyError,TypeError,SyntaxError):pass
    return {}

def failure_text(error):
    if error=='execution_environment_preparation_required':return '실행 환경 준비 필요: 요청한 장치를 사용할 수 있는 Python 환경을 준비·연결한 뒤 같은 회차를 재시도하세요. 모델 코드 자동 수정은 중단했습니다.'
    return '선행 회차의 결과 기록이 없어 다음 계획을 만들지 못했습니다. (blocked_missing_result_cycle)' if error=='blocked_missing_result_cycle' else str(error)


def record_transition(previous,state):
    experiment=state.get('competition');phase=state.get('phase')
    trial=state.get('current_trial') or state.get('next_trial')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',str(experiment or '')) or not re.fullmatch(r'trial_\d+',str(trial or '')):return
    if phase not in PHASES and state.get('status') in ACTIVE:return
    previous_trial=previous.get('current_trial') or previous.get('next_trial')
    if previous.get('competition')==experiment and previous.get('status') in ACTIVE and previous_trial and previous_trial!=trial:
        record_transition({}, {**previous,'status':'completed'})
    folder=trial_dir(experiment,trial)/'internal';path=folder/'workflow_progress.json'
    try:record=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):record={}
    if not record or (record.get('status')!='running' and state.get('status') in ACTIVE):
        record={'schema_version':1,'competition':experiment,'trial_id':trial,'attempt_id':uuid4().hex[:12],
                'started_at':now(),'status':'running','tasks':[],'owner_pid':state.get('pid') or os.getpid()}
    tasks=record['tasks']; terminal=state.get('status') not in ACTIVE
    status='failed' if state.get('status')=='failed' else 'interrupted' if state.get('status') in {'paused','stopped'} else 'completed'
    events=[];stamp=now()
    for task in tasks:
        if task['status'] in {'started','running'} and (terminal or task['work_id']!=phase):
            task.update(status=status if terminal else 'completed',updated_at=stamp,finished_at=stamp)
            if task['work_id']=='checking_execution_environment':
                try:
                    check=json.loads((folder/'execution_environment_check.json').read_text(encoding='utf-8'))
                    task['observed'].update(environment_target=(check.get('request') or {}).get('target'),torch_version=check.get('torch_version'),environment_reason=check.get('message'))
                except (OSError,ValueError):pass
            if task['status']=='completed':task['observed'].update(code_evidence(experiment,task['work_id']))
            if terminal and state.get('error'):task['observed']['error']=failure_text(state['error'])
            events.append(deepcopy(task))
    # A repeated code-writer attempt may stay in the same phase. Keep the
    # unsuccessful previous attempt distinct rather than silently completing it.
    attempt=state.get('code_writer_attempt')
    retry=phase=='writing_model' and attempt is not None and previous.get('phase')==phase and previous.get('code_writer_attempt')!=attempt
    if retry:
        for task in tasks:
            if task['work_id']==phase and task['status']=='started':
                task.update(status='interrupted',updated_at=stamp,finished_at=stamp)
                task['observed']['error']='코드 작성 검토 후 재시도합니다. 이전 시도는 실행 완료로 간주하지 않습니다.'
                events.append(deepcopy(task))
    if not terminal and phase in PHASES and not any(t['work_id']==phase and t['status']=='started' for t in tasks):
        task={'task_id':record['attempt_id']+':loop:'+phase+':'+str(len(tasks)+1),'work_id':phase,'name':PHASES[phase],
              'source':'loop','status':'started','started_at':stamp,'updated_at':stamp,'observed':{}}
        tasks.append(task);events.append(deepcopy(task))
        if phase=='writing_model' and attempt is not None:task['observed']['attempt']=attempt;events[-1]=deepcopy(task)
    record['status']='running' if not terminal else status
    record['last_event']={'details':{'error':state.get('error')}}
    if events:
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'workflow_events.jsonl').open('a',encoding='utf-8') as stream:
            for event in events:
                record['event_sequence']=record.get('event_sequence',0)+1
                row={'schema_version':1,'competition':experiment,'trial_id':trial,'attempt_id':record['attempt_id'],
                     'sequence':record['event_sequence'],'time':event['updated_at'],'kind':'task_progress',
                     'stage':event['work_id'],'task_id':event['task_id'],'task_name':event['name'],
                     'status':event['status'],'source':event['source'],'details':event['observed']}
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        atomic_json(path,record)


def merge_observation(folder, observation, loop):
    try:workflow=json.loads((folder/'internal/workflow_progress.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):workflow={}
    current=loop.get('current_trial') or loop.get('next_trial') or loop.get('start_trial')
    if not workflow and current==folder.name and loop.get('phase') in PHASES and loop.get('status') in ACTIVE|{'failed'}:
        status='failed' if loop['status']=='failed' else 'started'
        workflow={'status':'failed' if status=='failed' else 'running','started_at':loop.get('updated_at',''),
                  'tasks':[{'task_id':'confirmed-loop-state','work_id':loop['phase'],'name':PHASES[loop['phase']],
                            'source':'loop_state','status':status,'started_at':None,'observed':{'error':failure_text(loop.get('error','원인 미기록'))} if status=='failed' else {}}]}
    if not workflow:return observation
    if current==folder.name and workflow.get('status')=='running' and loop.get('status') in {'failed','paused','stopped'}:
        status='failed' if loop['status']=='failed' else 'interrupted'
        workflow['status']=status
        for task in workflow.get('tasks',[]):
            if task['status'] in {'started','running'}:
                task['status']=status
                task.setdefault('observed',{})['error']=failure_text(loop.get('error') or '실험 실행이 중단되었습니다.')
    result=deepcopy(workflow)
    # An old core attempt is not the new planning/coding attempt.
    def timestamp(value):
        try:return datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()
        except (ValueError,TypeError):return 0
    if observation and timestamp(observation.get('started_at'))>=timestamp(workflow.get('started_at')):
        from .progress_timeline import observed_tasks
        result={**observation,**workflow,'tasks':workflow['tasks']+observed_tasks(observation)}
        result['tasks'].sort(key=lambda task:timestamp(task.get('started_at') or task.get('observed_at')))
    # Backward-compatible display context comes only from this attempt, never
    # today's workspace/profile. Old workflow rows have no code-boundary data;
    # identify the executed model as such instead of claiming an old writer
    # necessarily produced that same model.
    if result.get('progress_context'):
        from execution_core.progress_metadata import clean_label_names
        result['progress_context']['class_label_names']=clean_label_names(result['progress_context'].get('class_label_names'))
    return result
