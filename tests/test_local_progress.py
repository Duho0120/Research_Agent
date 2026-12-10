import http.client
import json
import threading
from urllib.parse import urlencode

import pytest
from research_agent import simple_yaml
from research_agent.local_progress import payload
from execution_core.observation import RunObservation


@pytest.fixture
def history(tmp_path_factory,monkeypatch):
    root=tmp_path_factory.mktemp('p')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(root/'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(root/'runtime'))
    simple_yaml.dump({'competition':{'name':'demo','metric':'macro_f1','objective':'maximize'},
                      'current_state':{'active_trial':'trial_002'}},root/'app/competitions/demo/state.yaml')
    trial=root/'app/experiments/demo/trial_001';trial.mkdir(parents=True)
    (trial/'metrics.json').write_text(json.dumps({'metric':'macro_f1','objective':'maximize','cv_score':0,
        'fit_seconds':0,'n_train':60,'holdout_count':20,'split':{'strategy':'predefined','seed':42,'fingerprint':'own-split'}}),encoding='utf-8')
    following=trial.parent/'trial_002';following.mkdir()
    (following/'demo_experiment_plan.json').write_text('{"status":"ready"}',encoding='utf-8')
    return root,trial,following


def test_history_uses_own_metrics_and_does_not_invent_epochs_or_group_checks(history):
    _,_,_=history
    result=payload('demo')
    assert result['trial']=='trial_001'  # planned next trial does not replace the latest actual result
    html=result['html']
    assert '0.000000' in html and '0.000초' in html
    assert '학습 60 / 검증 20' in html and 'own-split' in html
    assert 'epoch·loss는 미기록' in html and '그룹 중복 검사 결과는 미기록' in html
    assert 'data-history-summary="true"' in html
    assert '기술 로그' not in html and 'progress-record-options' not in html
    assert 'data-progress-trial-select' not in html
    assert 'research-progress-log' in html and '<table' not in html
    assert 'data-open-artifact=' not in html


def test_current_phase_is_taken_only_from_the_same_experiment(history):
    root,_,_=history
    (root/'runtime').mkdir()
    (root/'runtime/auto_loop_state.json').write_text(json.dumps({'competition':'demo','status':'running','current_trial':'trial_002','phase':'writing_model'}),encoding='utf-8')
    assert '현재 작업: 모델 코드 작성' in payload('demo')['html']
    assert payload('demo')['trial']=='trial_002'
    row=json.loads((root/'runtime/auto_loop_state.json').read_text());row['competition']='other'
    (root/'runtime/auto_loop_state.json').write_text(json.dumps(row),encoding='utf-8')
    assert not payload('demo')['active'] and payload('demo')['trial']=='trial_001'


def test_attempt_selection_preserves_completed_score_and_reports_timeout(history):
    _,trial,_=history
    first=RunObservation(trial,competition='demo',trial_id='trial_001',execution_model='contract')
    first.emit('fit','completed',details={'fit_seconds':1.5})
    first.finish('completed',cv_score=.75,metric='macro_f1')
    second=RunObservation(trial,competition='demo',trial_id='trial_001',execution_model='contract')
    second.emit('fit','started');second.finish('failed',failed_stage='timeout',cv_score=None)
    latest=payload('demo','trial_001')
    assert '시간 초과' in latest['html']
    assert 'data-stage="training" data-stage-status="started"' not in latest['html']
    selected=payload('demo','trial_001',first.attempt_id)
    assert '.75' in selected['html'] and '시간 초과' not in selected['html']
    assert 'data-progress-attempt-select' not in selected['html']
    assert selected['attempt']==first.attempt_id


def test_invalid_trial_or_attempt_cannot_escape_experiment(history):
    for args in [('..',''),('demo','../trial_001'),('demo','trial_999'),('demo','trial_001','../summary')]:
        with pytest.raises(ValueError):payload(*args)


def test_prejournal_failure_is_not_shown_as_an_unstarted_plan(history):
    _,trial,_=history
    (trial/'metrics.json').unlink()
    (trial/'workspace_run.json').write_text(json.dumps({'status':'failed','failed_stage':'fit','failure':{'error':'RuntimeError: historical fixture'}}),encoding='utf-8')
    html=payload('demo','trial_001')['html']
    assert 'data-attempt-status="failed"' in html and 'historical fixture' in html
    assert '실행 전 계획' not in html


def test_progress_route_requires_local_capability_and_returns_read_only_html(history):
    _,trial,_=history
    from research_agent.desktop_app import create_server
    before=(trial/'metrics.json').read_bytes()
    with create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        try:
            path='/_desktop/execution-progress?'+urlencode({'competition':'demo'})
            client.request('GET',path);response=client.getresponse();response.read();assert response.status==403
            cookie={'Cookie':f'{server.cookie_name}={server.access_token}'}
            client.request('GET',path,headers=cookie);response=client.getresponse();data=json.loads(response.read())
            assert response.status==200 and data['ok'] and 'research-progress-log' in data['html']
            assert 'data-progress-trial-select' not in data['html']
            assert (trial/'metrics.json').read_bytes()==before
            client.request('GET','/_desktop/assets/progress.js',headers=cookie)
            response=client.getresponse();assert response.status==200
            asset=response.read()
            assert b'sessionStorage' not in asset and b'data-progress-trial-select' not in asset
        finally:client.close();server.shutdown();thread.join(timeout=5)
