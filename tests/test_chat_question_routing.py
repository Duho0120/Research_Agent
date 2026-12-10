import json
from pathlib import Path
from unittest.mock import patch
import pytest
from research_agent.chat_question_context import resolve_question
from research_agent.experiment_qa import answer_experiment_question,_question_payload
from research_agent.experiment_qa_retrieval import retrieve_experiment_evidence,_fit_budget


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')


@pytest.fixture
def records(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    def add(number,score,*,objective='maximize',metric='macro_f1',condition='fixed'):
        folder=tmp_path/'experiments/example'/f'trial_{number:03}'
        write(folder/'metrics.json',{'cv_score':score,'metric':metric,'objective':objective,'personal_comparison_id':condition,
             'class_label_names':{'0':'정상','1':'병상 이탈'},'classification_report':{'classes':{'0':{'f1':score,'support':10},'1':{'f1':.6,'support':10}}}})
        write(folder/'internal/execution_observation.json',{'status':'completed','attempt_id':'attempt','framework':{'fit':{'class_name':'AnyModel','parameter_count':10}}})
        write(folder/'internal/executed_trial_facts.json',{'trial_id':folder.name,'validation':{'stratify':False}})
        return folder
    add(10,.9);folder=add(11,.8)
    write(folder/'internal/execution/attempt/split_manifest.json',{'strategy':'predefined','seed':42,'ratio':.2,'n_train':3,'n_holdout':1,'group_key':'group','group_check':'passed'})
    (folder/'internal/execution/attempt/sample_assignments.csv').write_text('sample_id,split,group\na:0,train,A\na:5,train,A\nb:0,train,B\nc:0,holdout,C\n',encoding='utf-8')
    return tmp_path,add


def test_best_is_not_latest_and_regression_uses_minimum(records):
    root,add=records
    assert resolve_question(root,'example','trial_011','베스트 회차 성능')['target_trials']==['trial_010']
    add(12,.5,objective='minimize',metric='mae',condition='regression')
    add(13,.7,objective='minimize',metric='mae',condition='regression')
    assert resolve_question(root,'example','trial_013','베스트 회차')['target_trials']==['trial_012']


def test_topic_switch_does_not_inherit_roi_or_old_trial(records):
    root,_=records
    history=[{'role':'user','content':'10회차 정상 성능과 ROI 전처리 적용됐어?'}]
    ctx=resolve_question(root,'example','trial_011','검증셋은 어떻게 분리했어?',history)
    assert ctx['topics']==['split'] and ctx['target_trials']==['trial_011']
    evidence=retrieve_experiment_evidence(root,'example','trial_011',ctx['question'],context=ctx)
    assert 'split_manifest.json' in evidence[0][0]
    payload=json.loads(evidence[0][1]);assert payload['split']['group_overlap']==0
    assert payload['split']['actual_holdout_fraction']==.25


def test_followup_uses_previous_resolved_context(records):
    root,_=records
    history=[{'role':'assistant','content':'some answer','metadata':{'qa_context':{'topics':['split'],'target_trials':['trial_010']}}}]
    ctx=resolve_question(root,'example','trial_011','그럼 이전 회차는?',history)
    assert ctx['target_trials']==['trial_009'] and ctx['topics']==['split']


@pytest.mark.parametrize('question',['Macro-F1이 뭐야?','F1과 accuracy의 차이는?','시나리오별로 나누는 게 왜 좋아?','F1은 어떻게 계산해?'])
def test_general_questions_do_not_require_experiment_evidence(records,question):
    root,_=records
    ctx=resolve_question(root,'example','trial_011',question)
    assert ctx['kind']=='general'
    assert retrieve_experiment_evidence(root,'example','trial_011',question)==[]


def test_general_llm_called_without_documents(records):
    root,_=records
    class Client:
        def create_response(self,payload):
            assert '일반 지식' in payload['input']
            return {'output_text':'Macro-F1은 클래스별 F1의 산술평균입니다.'}
    result=answer_experiment_question('example','trial_011','Macro-F1이 뭐야?',client=Client())
    assert result['mode']=='low_cost_llm' and result['sources']==[]
    assert result['qa_context']['kind']=='general'


def test_primary_split_is_answered_offline(records):
    result=answer_experiment_question('example','trial_011','검증셋은 어떻게 분리했어?',use_llm=False)
    assert 'predefined' in result['answer'] and '42' in result['answer']
    assert 'stratify' not in result['answer']


def test_unknown_citation_rejected_and_failure_is_visible(records):
    class Client:
        def create_response(self,payload):return {'output_text':'허구의 분할입니다 [E999]'}
    result=answer_experiment_question('example','trial_011','검증셋은 어떻게 분리했어?',client=Client())
    assert result['mode']=='local_evidence' and 'not retrieved' in result['warning']
    assert '허구' not in result['answer']


def test_json_budget_does_not_cut_an_object():
    selected=_fit_budget([('first',json.dumps({'value':'x'*9900}),1),('second',json.dumps({'value':'y'*500}),1)])
    assert len(selected)==1
    for _,text in selected:json.loads(text)


def test_experiment_reads_do_not_mutate_data(records):
    root,_=records
    before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    answer_experiment_question('example','trial_011','검증셋은 어떻게 분리했어?',use_llm=False)
    after={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert before==after


def test_other_experiment_cannot_be_used(records):
    root,_=records
    write(root/'experiments/private/trial_011/internal/execution/attempt/split_manifest.json',{'seed':99999})
    evidence=retrieve_experiment_evidence(root,'example','trial_011','검증셋은 어떻게 분리했어?')
    assert '99999' not in '\n'.join(text for _,text in evidence)


def test_scores_use_trial_measurements_without_sqlite(records):
    root,_=records
    evidence=retrieve_experiment_evidence(root,'example','trial_011','Macro-F1 점수 알려줘')
    summary=next(json.loads(text) for source,text in evidence if source=='sqlite:trial_summary')
    assert summary['trials'][0]['local_score']==.8
    assert summary['trials'][0]['score_source'].endswith('trial_011/metrics.json')


def test_pending_plan_is_not_executed_fact(records):
    root,_=records
    write(root/'experiments/example/trial_012/internal/demo_experiment_plan.json',{'status':'ready','plan_title':'future idea','change_details':['Only a plan']})
    ctx=resolve_question(root,'example','trial_011','다음 회차 계획은?')
    assert ctx['target_trials']==['trial_012']
    evidence=retrieve_experiment_evidence(root,'example','trial_011','다음 회차 계획은?',context=ctx)
    assert json.loads(evidence[0][1])['evidence_kind']=='plan_intent'


def test_raw_prompt_and_debug_artifacts_not_used_as_evidence(records):
    root,_=records
    path=root/'experiments/example/trial_011/debug/demo_plan_api_request.json'
    write(path,{'message':'검증 분할 seed 99999'})
    evidence=retrieve_experiment_evidence(root,'example','trial_011','검증 분할 seed 알려줘')
    assert '99999' not in '\n'.join(text for _,text in evidence)


def test_chat_reloads_resolved_context_and_trace(records):
    root,_=records
    from research_agent.chat_history import answer_chat_question,chat_history_snapshot
    result=answer_chat_question('example','trial_011','검증셋은 어떻게 분리했어?',use_llm=False,db_path=root/'chat.sqlite3')
    snapshot=chat_history_snapshot('example',session_id=result['session']['session_id'],db_path=root/'chat.sqlite3')
    meta=snapshot['messages'][-1]['metadata']
    assert meta['qa_context']['topics']==['split']
    assert meta['qa_trace']['evidence'][0]['source'].endswith('split_manifest.json')


def test_same_topic_followup_keeps_best_reference_but_ui_change_does_not(records):
    root,_=records
    history=[{'role':'assistant','metadata':{'qa_context':{'topics':['split'],'target_trials':['trial_010'],'selected_trial':'trial_011'}}}]
    assert resolve_question(root,'example','trial_011','시나리오 안에서 나눈 거야?',history)['target_trials']==['trial_010']
    assert resolve_question(root,'example','trial_009','검증셋 분리는?',history)['target_trials']==['trial_009']


def test_unknown_explicit_trial_does_not_fall_back_to_global_memory(records):
    root,_=records
    path=root/'memory/example/summary.md';path.parent.mkdir(parents=True)
    path.write_text('macro_f1 cv_score 0.9999',encoding='utf-8')
    evidence=retrieve_experiment_evidence(root,'example','trial_011','999회차 Macro-F1 점수는?')
    assert not evidence


def test_best_and_latest_comparison_fetches_both(records):
    root,_=records
    ctx=resolve_question(root,'example','trial_011','베스트 회차의 클래스별 성능을 최신 회차와 구분해서 알려줘')
    assert ctx['target_trials']==['trial_010','trial_011']
    evidence=retrieve_experiment_evidence(root,'example','trial_011',ctx['question'],context=ctx)
    measured=[json.loads(text)['trial_id'] for source,text in evidence if source.startswith('measured:')]
    assert set(measured)=={'trial_010','trial_011'}


def test_chat_bubble_records_resolved_trial_not_ui_trial(records):
    root,_=records
    from research_agent.chat_history import answer_chat_question
    result=answer_chat_question('example','trial_011','베스트 회차 클래스별 성능은?',use_llm=False,db_path=root/'chat.sqlite3')
    assert result['history']['messages'][-1]['trial_id']=='trial_010'


def test_truncated_llm_answer_is_not_reported_as_complete(records):
    class Client:
        def create_response(self,payload):
            return {'status':'incomplete','incomplete_details':{'reason':'max_output_tokens'},'output_text':'검증 데이터는 자체 통계를 구하'}
    result=answer_experiment_question('example','trial_011','검증셋은 어떻게 분리했어?',client=Client())
    assert result['mode']=='local_evidence'
    assert 'incomplete' in result['warning']
    assert '자체 통계를 구하' not in result['answer']
    assert result['qa_trace']['response_status']=='incomplete'


def test_preprocessing_evidence_includes_training_and_prediction_calls(records):
    root,_=records
    path=root/'experiments/example/trial_011/internal/code_snapshot/model.py';path.parent.mkdir(parents=True)
    path.write_text('def _normalize(x): return x\ndef _fit_stats(x): return {}\ndef _transform(x,stats): return x\ndef _prepare_training(samples):\n raw=_normalize(samples)\n stats=_fit_stats(raw)\n return _transform(raw,stats),stats\ndef fit(samples): return _prepare_training(samples)\ndef predict_batch(fitted,samples):\n raw=_normalize(samples)\n return _transform(raw,fitted["stats"])\n',encoding='utf-8')
    evidence=retrieve_experiment_evidence(root,'example','trial_011','전처리가 학습과 검증에 어떻게 적용됐어?')
    code=next(json.loads(text) for source,text in evidence if source.endswith('model.py'))
    assert any(row['caller']=='predict_batch' and 'fitted' in row['code'] for row in code['call_flow'])
    assert any(row['caller']=='_prepare_training' and '_fit_stats' in row['code'] for row in code['call_flow'])


def test_training_observations_survive_many_setup_events(records):
    root,_=records
    path=root/'experiments/example/trial_011/internal/execution_observation.json'
    obs=json.loads(path.read_text(encoding='utf-8'))
    obs['tasks']=[{'work_id':f'preprocessing_{i}','status':'completed','observed':{'learning_rate':.1+i}} for i in range(10)]
    obs['tasks'].append({'work_id':'any_backend_training','status':'completed','observed':{'role':'training','epochs':30,'epoch':30,'learning_rate':.0006}})
    write(path,obs)
    evidence=retrieve_experiment_evidence(root,'example','trial_011','실제 모델 학습 조건은?')
    data=next(json.loads(text) for source,text in evidence if source.endswith('pipeline_summary.json'))
    assert data['tasks'][0]['measurement_phase']=='training'
    assert data['tasks'][0]['observed']['epochs']==30
    assert data['tasks'][0]['observed']['learning_rate']==.0006


def test_failed_next_trial_is_not_mistaken_for_latest_completed(records):
    root,_=records
    write(root/'demo_workspaces/_runtime/auto_loop_state.json',{'competition':'example','status':'failed','current_trial':None,'next_trial':'trial_012','last_completed_trial':'trial_011','error':'code_writer_blocked'})
    write(root/'experiments/example/trial_012/contract_coding_result.json',{'status':'blocked','blocking_issues':['Unsupported requested operation']})
    ctx=resolve_question(root,'example','trial_011','지금 왜 멈췄어?')
    assert ctx['target_trials']==['trial_012']
    evidence=retrieve_experiment_evidence(root,'example','trial_011',ctx['question'],context=ctx)
    assert json.loads(evidence[0][1])['state']['error']=='code_writer_blocked'
    assert 'Unsupported requested operation' in '\n'.join(text for _,text in evidence)


def test_whole_history_request_does_not_collapse_to_one_best_trial(records):
    root,_=records
    ctx=resolve_question(root,'example','trial_011','전체 회차 점수와 베스트를 알려줘')
    assert set(ctx['target_trials'])=={'trial_010','trial_011'}
    assert resolve_question(root,'example','trial_011','베스트 회차의 전체 클래스 성능은?')['target_trials']==['trial_010']


def test_leaderboard_best_is_distinct_from_local_best(records):
    root,_=records
    for trial,value in [('trial_010',.1),('trial_011',.7)]:
        path=root/'experiments/example'/trial/'metrics.json'
        metrics=json.loads(path.read_text(encoding='utf-8'));metrics['lb_score']=value;write(path,metrics)
    assert resolve_question(root,'example','trial_011','리더보드 베스트 회차는?')['target_trials']==['trial_011']
    assert resolve_question(root,'example','trial_011','로컬 베스트 회차는?')['target_trials']==['trial_010']
