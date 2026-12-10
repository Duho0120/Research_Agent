import json
from unittest.mock import Mock
import pytest
from research_agent.interface_contract import submit_human_insight
from research_agent.user_insight_policy import interpret_user_insight,build_next_trial_user_insight_override
from research_agent.insight_context import context_for_record
from research_agent.demo_one_cycle import build_demo_plan_payload

ROI_TEXT='스켈레톤 좌표와 ROI 좌표간의 관계를 따져봐. 정상은 ROI 안에서 행동하고 병상 이탈은 바깥으로 나가는 동작이야.\n\n이 단서를 활용하도록 전처리 방법을 찾아서 적용해볼래?'


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr('research_agent.user_insight_policy.load_latest_decision_context',lambda *args:{'active_axis':'preprocessing','axis_attempt_count':1,'recommended_base_trial':'trial_003'})
    return tmp_path


@pytest.mark.parametrize('text',[ROI_TEXT,'검증 데이터는 미래 7일이므로 시간 누수를 피해야 해.\n결측치 전처리 방법을 변경해줘.'])
def test_single_request_preserves_rationale_in_record_and_both_planner_routes(isolated,text):
    saved=submit_human_insight('example','trial_003',insight=text)['data']['insight']
    assert saved['raw_text']==text and saved['request_text']==text
    override=build_next_trial_user_insight_override('example','trial_003','trial_004')
    assert override['insight_context']['original_text']==text
    for active in [None,'preprocessing']:
        context={'source_trial_id':'trial_003','user_insight_override':override,
                 'decision_context':{'active_axis':active,'axis_attempt_count':1}}
        payload=build_demo_plan_payload(context,model='test')
        prompt=payload['input'][1]['content']
        assert json.dumps(text,ensure_ascii=False) in prompt
        assert 'original_text' in prompt


def test_sequential_requests_keep_context_but_only_one_action(isolated):
    text='이 데이터는 센서 노이즈가 있어.\n먼저 GPU로 학습해줘. 그 다음 학습률을 0.001로 변경해줘.'
    submit_human_insight('example','trial_003',insight=text)
    first=build_next_trial_user_insight_override('example','trial_003','trial_004')
    assert first['active_axis']=='execution_environment'
    assert '학습률' not in first['user_insight']
    assert first['insight_context']['original_text']==text
    assert first['insight_context']['deferred_requests'][0]['axis']=='hyperparameter_tuning'
    assert 'Execute only the selected' in first['insight_context']['policy']


def test_legacy_record_full_context_and_coder_handoff(isolated,monkeypatch):
    from research_agent import contract_coding as coding,personal_experiment
    legacy={'axis':'preprocessing','raw_text':ROI_TEXT,'request_text':'전처리 방법을 찾아 적용해줘',
            'interpretation':{'request_text':'전처리 방법을 찾아 적용해줘'}}
    assert context_for_record(legacy)['original_text']==ROI_TEXT
    monkeypatch.setattr('research_agent.user_insight_policy._insight_for_target_trial',lambda *args:legacy)
    monkeypatch.setattr(coding,'load_execution_profile',lambda *args:{'project_root':str(isolated)})
    monkeypatch.setattr(coding,'_restore_base_code',lambda *args:({},[]))
    monkeypatch.setattr(personal_experiment,'settings_for_planner',lambda *args:None)
    handoff=coding.build_contract_handoff('example','trial_004',plan='Use supplied relationships',primary_axis='preprocessing')
    assert ROI_TEXT in handoff['prompt']
    assert 'missing or forbidden' in handoff['prompt']


def test_forwarding_does_not_modify_completed_interpretation(isolated):
    record={'status':'applied','raw_text':ROI_TEXT,'axis':'preprocessing','request_text':'전처리 적용'}
    original=json.dumps(record,ensure_ascii=False)
    context_for_record(record)
    assert json.dumps(record,ensure_ascii=False)==original
