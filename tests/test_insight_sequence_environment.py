import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from research_agent.interface_contract import submit_human_insight
from research_agent.user_insight_policy import (
    interpret_user_insight, build_next_trial_user_insight_override, mark_user_insight_applied,
    user_insight_record_by_id, insight_target_trial, _read_jsonl, _write_jsonl,
)
from research_agent.insight_queue import environment_plan_issues, queued_requests


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr('research_agent.user_insight_policy.load_latest_decision_context',lambda competition:{'recommended_base_trial':'trial_003','active_axis':'preprocessing','axis_attempt_count':1})
    return tmp_path


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def register(text):
    return submit_human_insight('example','trial_003',insight=text)['data']['insight']


def test_arc_request_is_not_model_change_and_continuation_is_not_second_axis():
    result=interpret_user_insight('다음 회차에서는 Intel Arc GPU를 활용해 학습 시간을 줄이고 싶습니다. PyTorch XPU 지원 여부를 확인하고, 사용 가능하면 모델과 입력 데이터를 XPU로 옮겨 학습해주세요. 실제 사용 장치와 시간을 기록해주세요.\n개선안 도출 후 적용은 이어서 진행해주세요')
    assert result['axis']=='execution_environment'
    assert result['execution_request']['target']=='xpu'
    assert not result.get('requests')


@pytest.mark.parametrize('text',[
    'GPU로 학습하고 학습률을 0.001로 조정해주세요',
    'GPU로 학습. 그리고 학습률을 0.001로 조정해주세요',
    'GPU 학습과 학습률 0.001 조정을 해주세요',
])
def test_independent_requests_preserve_order_and_parameter_values(text):
    result=interpret_user_insight(text)
    assert [item['axis'] for item in result['requests']]==['execution_environment','hyperparameter_tuning']
    assert '0.001' in result['requests'][1]['request_text']
    assert '학습률' not in result['requests'][0]['request_text']


def test_cpu_training_then_jetson_inference_are_distinct_requests():
    result=interpret_user_insight('CPU로 학습해주세요. 그 다음 Jetson에서 추론해주세요')
    assert [item['execution_request']['target'] for item in result['requests']]==['cpu','jetson']
    assert [item['execution_request']['phase'] for item in result['requests']]==['training','inference']
    assert interpret_user_insight('GPU는 사용하지 말고 학습률을 변경해주세요')['axis']=='hyperparameter_tuning'
    assert interpret_user_insight('GPU는 사용하지 않고 전처리는 유지해주세요')['axis']!='execution_environment'


def test_sequence_waits_for_verified_evaluation_then_moves_once_using_accepted_base(isolated):
    root=isolated
    base=root/'experiments/example/trial_003'
    write(base/'metrics.json',{'cv_score':.7})
    write(base/'internal/executed_trial_facts.json',{'model':{'parameters':{'learning_rate':.01}}})
    registered=register('Intel Arc GPU로 학습해주세요. 그리고 학습률을 0.001로 조정해주세요')
    first=build_next_trial_user_insight_override('example','trial_003','trial_004')
    assert first['active_axis']=='execution_environment' and first['base_trial_id']=='trial_003'
    assert '학습률' not in first['user_insight']
    assert len(queued_requests('example'))==1
    assert insight_target_trial(queued_requests('example')[0]) is None
    assert build_next_trial_user_insight_override('example','trial_004','trial_005')['status']=='blocked'
    facts={'primary_change_axis':'execution_environment:xpu','execution_environment':{'training':{'device':'xpu:0'}},'model':{'parameters':{'learning_rate':.01}}}
    assert mark_user_insight_applied('example','trial_004',facts)['application_check']['applied']
    # Passing execution alone is not enough: evaluation must finish too.
    assert build_next_trial_user_insight_override('example','trial_004','trial_005')['status']=='blocked'
    write(root/'experiments/example/trial_004/metrics.json',{'cv_score':.6})
    write(root/'experiments/example/trial_004/internal/workspace_result_cycle.json',{'status':'completed'})
    second=build_next_trial_user_insight_override('example','trial_004','trial_005')
    assert second['active_axis']=='hyperparameter_tuning' and second['base_trial_id']=='trial_003'
    assert second['axis_attempt_count']==1 and second['request_sequence']['index']==2
    assert 'GPU' not in second['user_insight']
    again=build_next_trial_user_insight_override('example','trial_004','trial_005')
    assert again['insight_id']==second['insight_id']
    assert user_insight_record_by_id('example',registered['insight_id'])['application_check']['trial_id']=='trial_004'
    assert not queued_requests('other-experiment')
    applied=mark_user_insight_applied('example','trial_005',{'primary_change_axis':'hyperparameter_tuning','model':{'parameters':{'learning_rate':.001}}})
    assert applied['application_check']['applied']
    assert build_next_trial_user_insight_override('example','trial_005','trial_006') is None


def test_unavailable_or_mismatched_device_does_not_consume_next_request(isolated):
    register('Intel Arc GPU로 학습하고 학습률을 0.001로 조정해주세요')
    build_next_trial_user_insight_override('example','trial_003','trial_004')
    result=mark_user_insight_applied('example','trial_004',{'primary_change_axis':'execution_environment','execution_environment':{'training':{'device':'cpu'}}})
    assert not result['application_check']['applied']
    write(isolated/'experiments/example/trial_004/internal/workspace_result_cycle.json',{'status':'completed'})
    assert build_next_trial_user_insight_override('example','trial_004','trial_005')['status']=='blocked'
    assert queued_requests('example')[0]['target_trial'] is None


def test_environment_requires_explicit_request_and_must_be_planned_when_requested(isolated):
    assert environment_plan_issues('example','trial_004',{'primary_change_axis':'execution_environment:xpu'})==['execution_environment_requires_researcher_insight']
    register('Intel Arc GPU로 학습해주세요')
    assert not environment_plan_issues('example','trial_004',{'primary_change_axis':'execution_environment:xpu'})
    assert environment_plan_issues('example','trial_004',{'primary_change_axis':'model_family:dilation'})==['researcher_execution_environment_request_missing_from_plan']
    assert environment_plan_issues('example','trial_005',{'primary_change_axis':'execution_environment'})


def test_pending_legacy_misclassification_is_upgraded_but_executed_record_is_preserved(isolated):
    registered=register('Intel Arc GPU로 학습해주세요')
    path=isolated/'memory/example/user_insights.jsonl'
    rows=_read_jsonl(path)
    rows[0].pop('request_parser_version');rows[0]['axis']='model_family';rows[0]['interpretation']={'axis':'model_family','needs_llm':False}
    _write_jsonl(path,rows)
    override=build_next_trial_user_insight_override('example','trial_003','trial_004')
    assert override['active_axis']=='execution_environment'
    saved=user_insight_record_by_id('example',registered['insight_id'])
    assert saved['interpretation_history'][0]['axis']=='model_family'
    rows=_read_jsonl(path);rows[0].pop('request_parser_version');_write_jsonl(path,rows)
    write(isolated/'experiments/example/trial_004/internal/execution_observation.json',{'status':'failed'})
    from research_agent.insight_queue import upgrade_pending_request
    before=path.read_bytes();upgrade_pending_request('example',rows[0]);assert path.read_bytes()==before


def test_new_insight_replaces_remaining_batch_without_erasing_history(isolated):
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    register('앙상블을 사용해주세요')
    rows=_read_jsonl(isolated/'memory/example/user_insights.jsonl')
    assert [row['status'] for row in rows]==['superseded','superseded','pending']
    assert build_next_trial_user_insight_override('example','trial_003','trial_004')['active_axis']=='model_ensemble'


def test_queue_is_visible_without_expander_and_restores_from_journal(isolated):
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    from research_agent.web_app import persistent_insight_notice
    html=persistent_insight_notice('',{'competition':'example','last_completed_trial':'trial_003','next_trial':'trial_004'})
    assert '요청 순서: 1/2' in html and '대기 요청' in html and '0.001' in html
    assert '<details' not in html


def test_blocked_queue_gate_does_not_create_a_phantom_next_trial(isolated):
    from research_agent.workspace_next_gate import _plan_with_context
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    source=isolated/'experiments/example/trial_004';source.mkdir(parents=True)
    outcome=_plan_with_context('example','trial_004','trial_005',source,{},status='planned',continuation_mode='can_continue',pending_human_review=False)
    assert outcome['status']=='blocked'
    assert not (isolated/'experiments/example/trial_005').exists()


def test_existing_next_plan_is_revised_for_promoted_request(isolated):
    from argparse import Namespace
    from scripts.generic_workspace_auto_loop import revise_planned_trial_for_pending_insight
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    build_next_trial_user_insight_override('example','trial_003','trial_004')
    mark_user_insight_applied('example','trial_004',{'primary_change_axis':'execution_environment','execution_environment':{'training':{'device':'xpu'}}})
    write(isolated/'experiments/example/trial_004/internal/workspace_result_cycle.json',{'status':'completed'})
    write(isolated/'experiments/example/trial_005/demo_experiment_plan.json',{'status':'ready','primary_change_axis':'feature_engineering'})
    args=Namespace(competition='example',allow_api=False,model='test',provider='openai',trial_llm_calls=None,strategy_calls_today=None)
    with patch('scripts.generic_workspace_auto_loop.prepare_workspace_trial_plan',return_value={'status':'planned'}) as prepare,patch('scripts.generic_workspace_auto_loop.save_loop_state'):
        assert revise_planned_trial_for_pending_insight(args,'trial_005')['status']=='planned'
    assert prepare.call_args.kwargs['user_insight_override']['active_axis']=='hyperparameter_tuning'


def test_environment_trial_does_not_autonomously_continue_for_three_attempts(isolated):
    from research_agent.trial_decision import write_trial_decision_card
    write_trial_decision_card('example','trial_001',metrics={'cv_score':.7,'objective':'maximize'})
    card=write_trial_decision_card('example','trial_002',plan={'primary_change_axis':'execution_environment:xpu','source_trial_id':'trial_001'},metrics={'cv_score':.69,'objective':'maximize'})
    assert card['active_axis'] is None
    assert any('researcher-only' in line for line in card['planner_constraints'])


def test_superseded_request_cannot_be_reopened_by_inflight_plan_or_upgrade(isolated):
    from research_agent.user_insight_policy import update_user_insight_record
    from research_agent.insight_queue import upgrade_pending_request
    old=register('GPU로 학습해주세요')
    register('앙상블을 사용해주세요')
    result=update_user_insight_record('example',old['insight_id'],status='planned')
    assert result['status']=='superseded'
    assert upgrade_pending_request('example',old)['status']=='superseded'


def test_author_identity_is_preserved_for_all_requests(isolated):
    from research_agent.user_insight_policy import update_user_insight_record
    record=register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    update_user_insight_record('example',record['insight_id'],author_user_id=5,author_name='researcher')
    assert queued_requests('example')[0]['author_user_id']==5


def test_reopening_the_same_planned_request_does_not_spend_attempts(isolated):
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    first=build_next_trial_user_insight_override('example','trial_003','trial_004')
    write(isolated/'experiments/example/trial_004/continuation_context.json',{'decision_context':{'user_insight_override':first}})
    for _ in range(4):
        same=build_next_trial_user_insight_override('example','trial_003','trial_004')
        assert same['axis_attempt_count']==1 and same['status']=='active'
    assert len(queued_requests('example'))==1


def test_device_destination_and_background_are_distinguished():
    from research_agent.insight_requests import environment_request,device_matches
    assert environment_request('XPU 대신 CPU로 바꿔주세요')['target']=='cpu'
    assert environment_request('Jetson에서 CPU로 추론해주세요')['target']=='cpu'
    jetson=environment_request('Jetson에서 추론해주세요')
    assert not device_matches({'device':'cuda','jetson':False},jetson)
    assert device_matches({'device':'cpu','jetson':True},jetson)
    assert interpret_user_insight('현재 GPU로 학습하고 있습니다. 학습률을 0.001로 바꿔주세요')['axis']=='hyperparameter_tuning'


def test_planner_cannot_choose_environment_from_old_axis_or_pipeline_suggestion(isolated):
    from contextlib import ExitStack
    from research_agent.agents import research_planner as planner
    with ExitStack() as stack:
        for name,value in {'load_state':{},'_latest_diagnosis_decision':{},'_latest_submission':None,'_latest_user_feedback':None,'_latest_or_create_pipeline_plan':{'primary_axis':'execution_environment'},'_latest_or_create_research_protocol':{},'load_latest_decision_context':{'active_axis':'execution_environment:xpu','axis_attempt_count':1,'axis_attempt_limit':3}}.items():
            stack.enter_context(patch.object(planner,name,return_value=value))
        assert planner.propose_next_experiment('example','trial_003','trial_004')['strategy']!='execution_environment'


def test_llm_can_return_multiple_grounded_request_spans():
    from research_agent.user_insight_policy import _interpret_with_low_cost_llm
    text='GPU로 학습해주세요. 데이터 수집 방식을 변경해주세요'
    class Client:
        def create_response(self,payload):
            return {'output':[{'content':[{'text':json.dumps({'requests':[
                {'axis':'execution_environment','request_text':'GPU로 학습해주세요'},
                {'axis':'user_insight','request_text':'데이터 수집 방식을 변경해주세요'},
            ]})}]}]}
    result=_interpret_with_low_cost_llm(text,fallback={'axis':'user_insight'},competition=None,trial_id=None,client=Client())
    assert len(result['requests'])==2 and result['requests'][0]['execution_request']['researcher_requested']


def test_different_queued_axis_uses_best_not_regressed_refinement_base(isolated):
    from research_agent.insight_queue import local_or_sequence_base
    write(isolated/'experiments/example/trial_003/metrics.json',{'cv_score':.7,'metric':'macro_f1'})
    write(isolated/'experiments/example/trial_004/metrics.json',{'cv_score':.6,'metric':'macro_f1'})
    context={'recommended_base_trial':'trial_004','best_decision_card':{'trial_id':'trial_003'}}
    assert local_or_sequence_base('example','trial_004',{'scope':'sequential_trial'},context,'trial_004')=='trial_003'


def test_successful_environment_with_equal_quality_is_kept_for_following_request(isolated):
    from research_agent.insight_queue import local_or_sequence_base
    register('GPU로 학습하고 학습률을 0.001로 조정해주세요')
    build_next_trial_user_insight_override('example','trial_003','trial_004')
    mark_user_insight_applied('example','trial_004',{'primary_change_axis':'execution_environment','execution_environment':{'training':{'device':'xpu'}}})
    for trial in ['trial_003','trial_004']:write(isolated/f'experiments/example/{trial}/metrics.json',{'cv_score':.7,'metric':'macro_f1'})
    context={'best_decision_card':{'trial_id':'trial_003'}}
    assert local_or_sequence_base('example','trial_004',{'scope':'sequential_trial'},context,'trial_003')=='trial_004'


def test_real_cpu_run_collects_measured_environment_for_each_phase(tmp_path,monkeypatch):
    import importlib.util
    if importlib.util.find_spec('torch') is None:pytest.skip('torch is not installed')
    from execution_core.orchestrator import run_trial
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    (tmp_path/'data_loader.py').write_text("def label_keys():return ['label']\ndef load_samples(data_dir,split):return [{'id':str(i),'x':float(i),'label':float(i)*2} for i in range(20)]\n")
    (tmp_path/'model.py').write_text("import torch\ndef fit(samples):\n    model=torch.nn.Linear(1,1).to('cpu')\n    x=torch.tensor([[s['x']] for s in samples]);y=torch.tensor([[s['label']] for s in samples])\n    optimizer=torch.optim.SGD(model.parameters(),lr=.0001)\n    optimizer.zero_grad();loss=((model(x)-y)**2).mean();loss.backward();optimizer.step()\n    return {'model':model,'device':'cpu'}\ndef predict(fitted,sample):\n    with torch.no_grad():return {'label':float(fitted['model'](torch.tensor([[sample['x']]])).item())}\n")
    result=run_trial(tmp_path,sys.executable,data_dir=tmp_path,metric='mae',write_submission_artifact=False,
                     trial_directory=tmp_path/'trial_001',competition='fixture',trial_id='trial_001')
    assert result['status']=='completed',result
    observation=json.loads(Path(result['observation']['summary_path']).read_text(encoding='utf-8'))
    summary=json.loads((Path(observation['attempt_directory'])/'pipeline_summary.json').read_text(encoding='utf-8'))
    for phase in ['training','inference']:
        assert summary['execution_environment'][phase]['device']=='cpu'
        assert summary['execution_environment'][phase]['device_source']=='model_parameters'
