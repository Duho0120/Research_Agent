import json
import sys
from pathlib import Path
from bs4 import BeautifulSoup
from execution_core.observation import RunObservation
from execution_core.orchestrator import run_trial
from research_agent.progress_timeline import render_timeline


def test_windows_snapshot_replace_retries_transient_reader_lock(tmp_path,monkeypatch):
    from execution_core.observation import atomic_json
    original=Path.replace
    calls=[]
    def replace(path,target):
        calls.append(str(target))
        if len(calls)<3:raise PermissionError('temporary reader lock')
        return original(path,target)
    monkeypatch.setattr(Path,'replace',replace)
    target=tmp_path/'summary.json'
    atomic_json(target,{'actual':1})
    assert json.loads(target.read_text(encoding='utf-8'))=={'actual':1}
    assert len(calls)==3


def test_only_observed_work_accumulates_and_epoch_updates_same_task(tmp_path):
    obs=RunObservation(tmp_path,competition='demo',trial_id='trial_001',execution_model='contract')
    assert not BeautifulSoup(render_timeline(obs.summary),'html.parser').select('.progress-task')
    obs.ingest(json.dumps({'event':'task_progress','task_id':'prepare','task_name':'표준화','status':'started'}),'stdout')
    obs.ingest(json.dumps({'event':'task_progress','task_id':'prepare','task_name':'표준화','status':'completed','observed':{'input_features':['x','y']}}),'stdout')
    obs.emit('fit','started')
    obs.ingest(json.dumps({'event':'task_progress','task_id':'training','task_name':'회귀 모델 학습','status':'started','observed':{'role':'training','model_name':'ToyRegressor','epochs':3}}),'stdout')
    for epoch in (1,2,3):
        obs.ingest(json.dumps({'event':'training_progress','epoch':epoch,'loss':1/epoch,'accuracy':.8}),'stdout')
    obs.snapshot()
    restored=json.loads(obs.latest_path.read_text(encoding='utf-8'))
    assert len(restored['tasks'])==3
    assert restored['tasks'][-1]['observed']['epoch']==3
    assert restored['tasks'][0]['status']=='completed'
    assert [task['work_id'] for task in restored['tasks']]==['prepare','fit','training']
    assert 'Epoch 3/3' in render_timeline(restored)
    assert 'data-progress-dots' in render_timeline(restored)
    obs.finish('failed',failed_stage='timeout')
    restored=json.loads(obs.latest_path.read_text(encoding='utf-8'))
    assert 'data-progress-dots' not in render_timeline(restored)
    assert '시간 초과' in render_timeline(restored)
    assert all(t['status'] not in {'started','running'} for t in restored['tasks'])
    assert '...' not in obs.events_path.read_text(encoding='utf-8')


def test_repeated_work_and_attempts_have_distinct_ids(tmp_path):
    obs=RunObservation(tmp_path,competition='demo',trial_id='trial_001',execution_model='contract')
    for _ in range(2):
        obs.emit('load_train','started');obs.emit('load_train','completed',details={'n_samples':10})
    obs.finish('completed',metric='mae',cv_score=1.5)
    previous=json.loads((obs.directory/'summary.json').read_text(encoding='utf-8'))
    retry=RunObservation(tmp_path,competition='demo',trial_id='trial_001',execution_model='contract')
    retry.emit('load_train','started')
    ids=[t['task_id'] for t in obs.summary['tasks']+retry.summary['tasks']]
    assert len(ids)==len(set(ids))
    assert json.loads((obs.directory/'summary.json').read_text(encoding='utf-8'))==previous


def test_process_recovery_persists_interruption_once(tmp_path,monkeypatch):
    from research_agent.execution_recovery import close_abandoned_observation
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    folder=tmp_path/'experiments/demo/trial_001'
    obs=RunObservation(folder,competition='demo',trial_id='trial_001',execution_model='contract')
    obs.emit('fit','started')
    monkeypatch.setattr('research_agent.cli_app.process_is_running',lambda pid:False)
    loop={'competition':'demo','current_trial':'trial_001','error':'process_not_running'}
    close_abandoned_observation(loop)
    first=obs.latest_path.read_bytes();events=obs.events_path.read_bytes()
    close_abandoned_observation(loop)
    assert first==obs.latest_path.read_bytes() and events==obs.events_path.read_bytes()
    assert json.loads(first)['tasks'][0]['status']=='interrupted'
    assert 'data-progress-dots' not in render_timeline(json.loads(first))


def test_real_child_events_persist_details_and_measured_epochs(tmp_path,monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    workspace=tmp_path/'workspace';workspace.mkdir()
    (workspace/'data_loader.py').write_text('''from execution_core.observation import report_task
def label_keys(): return ['label']
def load_samples(data_dir,split):
    report_task('window','시퀀스 구성','started',window_size=3,stride=1,input_features=['x'])
    data=[{'id':str(i),'x':i,'label':i%2} for i in range(30)]
    report_task('window','시퀀스 구성','completed',n_samples=len(data))
    return data
''',encoding='utf-8')
    (workspace/'model.py').write_text('''import json
from execution_core.observation import report_task
def fit(samples):
    report_task('normalize','측정된 정규화','started')
    report_task('normalize','측정된 정규화','completed',changes='검증 입력을 학습에 사용하지 않음')
    report_task('train','Toy 학습','started',role='training',model_name='Toy',epochs=3)
    for epoch in range(1,4): print(json.dumps({'event':'training_progress','epoch':epoch,'loss':1/epoch,'accuracy':.75}),flush=True)
    report_task('train','Toy 학습','completed')
    return None
def predict_batch(fitted,samples):return [{'label':s['x']%2} for s in samples]
''',encoding='utf-8')
    result=run_trial(workspace,sys.executable,data_dir=workspace,metric='macro_f1',classification_labels=[0,1],write_submission_artifact=False,
                     trial_directory=tmp_path/'trial_001',competition='demo',trial_id='trial_001')
    assert result['status']=='completed',result
    obs=json.loads(Path(result['observation']['summary_path']).read_text(encoding='utf-8'))
    tasks=obs['tasks'];training=next(t for t in tasks if t['work_id']=='train')
    assert training['observed']['epoch']==3 and training['observed']['loss']==1/3
    assert training['status']=='completed'
    assert tasks[-1]['work_id']=='score' and tasks[-1]['observed']['cv_score']==1
    text=BeautifulSoup(render_timeline(obs),'html.parser').get_text()
    assert '윈도우 3' in text and 'stride 1' in text and '검증 점수 1' in text
    assert '대회 테스트' not in text and 'data-progress-dots' not in render_timeline(obs)
