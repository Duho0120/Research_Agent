import json
from pathlib import Path
from research_agent.cli_app import _resolve_start_trial
from research_agent.workflow_progress import record_transition,merge_observation
from research_agent.progress_timeline import render_timeline


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def test_personal_orphan_context_cannot_skip_existing_plan(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr('research_agent.personal_experiment.load_registration',lambda key:{'status':'planned'})
    base=tmp_path/'experiments/demo'
    write(base/'trial_001/metrics.json',{'cv_score':.5})
    write(base/'trial_002/metrics.json',{'cv_score':.6})
    write(base/'trial_003/demo_experiment_plan.json',{'status':'ready','source_trial_id':'trial_002'})
    write(base/'trial_004/workspace_next_gate.json',{'status':'blocked_missing_result_cycle'})
    write(base/'trial_005/internal/personal_runtime_context.json',{'trial_id':'trial_005'})
    loop={'status':'failed','next_trial':'trial_005','error':'blocked_missing_result_cycle'}
    before={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}
    assert _resolve_start_trial('demo',loop)=='trial_003'
    monkeypatch.setattr('research_agent.personal_experiment.list_trials',lambda key:[{'trial_id':'trial_001','status':'completed'},{'trial_id':'trial_002','status':'completed'},{'trial_id':'trial_005','status':'discovered'}])
    from research_agent.personal_experiment import next_settings_trial
    assert next_settings_trial('demo')==('trial_003','trial_002')
    assert before=={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}
    write(base/'trial_005/internal/execution_observation.json',{'status':'failed'})
    assert _resolve_start_trial('demo',loop)=='trial_005'  # genuine execution is retryable


def test_planning_and_coding_are_durable_before_core_and_do_not_show_old_epochs(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    state={'competition':'demo','current_trial':'trial_003','next_trial':'trial_003','status':'running','phase':'planning'}
    record_transition({},state)
    folder=tmp_path/'experiments/demo/trial_003'
    record=json.loads((folder/'internal/workflow_progress.json').read_text(encoding='utf-8'))
    assert len(record['tasks'])==1 and record['tasks'][0]['status']=='started'
    assert 'data-progress-dots' in render_timeline(record)
    older={'started_at':'2000-01-01','status':'completed','tasks':[{'task_id':'old','work_id':'fit','name':'old-model','status':'completed','observed':{'epoch':90}}]}
    assert 'old-model' not in render_timeline(merge_observation(folder,older,state))
    coding={**state,'phase':'coding'}
    record_transition(state,coding)
    restored=merge_observation(folder,{},coding)
    assert [t['status'] for t in restored['tasks']]==['completed','started']
    failed={**coding,'status':'failed','error':'synthetic_coding_error'}
    record_transition(coding,failed)
    restored=merge_observation(folder,{},failed)
    html=render_timeline(restored)
    assert 'synthetic_coding_error' in html and 'data-progress-dots' not in html
    assert restored['tasks'][0]['status']=='completed'
    record_transition(failed,state)
    retry=merge_observation(folder,{},state)
    events=(folder/'internal/workflow_events.jsonl').read_text(encoding='utf-8')
    assert retry['attempt_id']!=restored['attempt_id'] and 'synthetic_coding_error' in events


def test_precore_failure_with_null_current_trial_is_shown_instead_of_previous_result(tmp_path,monkeypatch):
    from research_agent import simple_yaml
    from research_agent.local_progress import payload
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    simple_yaml.dump({'competition':{'name':'demo'}},tmp_path/'competitions/demo/state.yaml')
    write(tmp_path/'experiments/demo/trial_002/metrics.json',{'cv_score':.6,'metric':'macro_f1'})
    write(tmp_path/'experiments/demo/trial_005/internal/personal_runtime_context.json',{})
    write(tmp_path/'runtime/auto_loop_state.json',{'competition':'demo','status':'failed','current_trial':None,'start_trial':'trial_005','next_trial':'trial_005','phase':'planning','error':'blocked_missing_result_cycle'})
    response=payload('demo')
    assert response['trial']=='trial_005'
    assert 'blocked_missing_result_cycle' in response['html']
    assert '0.600000' not in response['html']


def test_dead_planning_process_closes_workflow_before_core_exists(tmp_path,monkeypatch):
    from research_agent.execution_recovery import close_abandoned_observation
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr('research_agent.cli_app.process_is_running',lambda pid:False)
    state={'competition':'demo','current_trial':None,'next_trial':'trial_003','status':'running','phase':'planning','pid':777}
    record_transition({},state)
    failed={**state,'status':'failed','pid':None,'error':'process_not_running'}
    close_abandoned_observation(failed)
    path=tmp_path/'experiments/demo/trial_003/internal/workflow_progress.json'
    saved=json.loads(path.read_text(encoding='utf-8'))
    assert saved['status']=='failed' and saved['tasks'][0]['status']=='failed'
    assert 'process_not_running' in saved['tasks'][0]['observed']['error']
    assert 'data-progress-dots' not in render_timeline(saved)
    record_transition(failed,state)
    retry=json.loads(path.read_text(encoding='utf-8'))
    assert retry['attempt_id']!=saved['attempt_id']
