import json
import hashlib
from pathlib import Path
import pytest
from research_agent.experiment_qa import answer_experiment_question,_question_payload
from research_agent.experiment_qa_retrieval import retrieve_experiment_evidence
from research_agent.chat_class_metrics import PREFIX,is_class_question


@pytest.fixture
def records(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr('research_agent.experiment_qa.project_root',lambda:tmp_path)
    def add(number,*,name='정상',f1=.6495,condition='same',status=None,classification=True,experiment='example'):
        p=tmp_path/'experiments'/experiment/f'trial_{number:03}';p.mkdir(parents=True)
        metrics={'trial_id':p.name,'cv_score':.7779,'metric':'macro_f1' if classification else 'mae',
                 'objective':'maximize' if classification else 'minimize','personal_comparison_id':condition,
                 'class_label_names':{'0':name,'1':'병상 이탈'}}
        if classification:metrics['classification_report']={'classes':{'0':{'f1':f1,'precision':.7,'recall':.6,'support':93},
            '1':{'f1':.6109,'precision':.62,'recall':.59,'support':171}},'labels':[0,1],'confusion_matrix':[[60,33],[70,101]]}
        (p/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False),encoding='utf-8')
        (p/'demo_experiment_plan.md').write_text('계획상 클래스별 F1은 0.9999이다.',encoding='utf-8')
        if status:
            (p/'internal').mkdir()
            (p/'internal/execution_observation.json').write_text(json.dumps({'status':status}))
        return metrics
    return tmp_path,add


@pytest.mark.parametrize('question',['10회차 클래스별 성능 점수 알려줘','10회차 정상과 병상 이탈 F1 알려줘','10회차 F1은?','10회차 병상 이탈 성능 알려줘'])
def test_actual_values_reach_evidence_before_score_shortcut(records,question):
    root,add=records;add(10)
    evidence=retrieve_experiment_evidence(root,'example','trial_001',question)
    assert evidence[0][0]==PREFIX+'trial_010'
    report=json.loads(evidence[0][1]);assert report['classes'][0]['f1']==.6495
    assert '0.9999' not in evidence[0][1]
    result=answer_experiment_question('example','trial_001',question,use_llm=False)
    assert '0.6495' in result['answer'] and '0.6109' in result['answer']
    assert 'trial_010' in result['answer'] and '병상 이탈' in result['answer']


def test_latest_explicit_and_followup_do_not_mix_trials(records):
    root,add=records;add(8,f1=.1);add(10,f1=.6495)
    history=[{'role':'user','content':'8회차 클래스별 F1 알려줘'}]
    current=answer_experiment_question('example','trial_008','10회차 클래스별 F1 알려줘',conversation=history,use_llm=False)
    assert 'trial_008' not in current['answer']
    follow=answer_experiment_question('example','trial_010','그럼 정상 F1은?',conversation=history,use_llm=False)
    assert 'trial_008' in follow['answer'] and '0.1000' in follow['answer']
    latest=answer_experiment_question('example','trial_008','최신 클래스별 성능 알려줘',conversation=history,use_llm=False)
    assert 'trial_010' in latest['answer'] and 'trial_008' not in latest['answer']


def test_missing_and_failed_attempts_do_not_use_plan_or_old_score(records):
    root,add=records;add(10,status='failed')
    for trial in ['10','11']:
        result=answer_experiment_question('example',None,f'{trial}회차 클래스별 성능 점수 알려줘',use_llm=False)
        assert '미측정' in result['answer'] and '0.6495' not in result['answer'] and '0.9999' not in result['answer']


def test_regression_and_other_experiment_are_not_class_results(records):
    root,add=records;add(10,classification=False);add(10,experiment='private_other',f1=.99)
    result=answer_experiment_question('example',None,'10회차 클래스별 F1 알려줘',use_llm=False)
    assert '미측정' in result['answer'] and '0.9900' not in result['answer']
    assert not is_class_question('Macro-F1 점수 알려줘')
    assert not is_class_question('What classifier did the model use?')


def test_conditions_names_and_nonfinite_values_are_preserved(records):
    root,add=records;add(8,name='옛 클래스',condition='old');add(10,name='새 클래스',condition='new',f1=float('nan'))
    result=answer_experiment_question('example',None,'8회차와 10회차 클래스별 성능 비교',use_llm=False)
    assert '옛 클래스' in result['answer'] and '새 클래스' in result['answer']
    assert '미측정' in result['answer'] and '개선으로 해석하지' in result['answer']
    assert 'nan' not in result['answer'].lower()


def test_llm_payload_gets_measured_values_without_network_or_record_mutation(records):
    root,add=records;add(10)
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    class Client:
        def create_response(self,payload):
            assert '0.6495' in payload['input'] and 'measured_class_metrics' in payload['input']
            assert 'evaluation_condition' in payload['input']
            return {'output_text':'trial_010 정상 F1 0.6495'}
    result=answer_experiment_question('example',None,'10회차 클래스별 점수 알려줘',client=Client())
    assert result['mode']=='low_cost_llm'
    after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    assert before==after


def test_comparison_budget_never_cuts_json_reports(records):
    root,add=records
    for n in range(1,15):add(n)
    evidence=retrieve_experiment_evidence(root,'example',None,'전체 회차 클래스별 F1 비교')
    reports=[json.loads(text) for source,text in evidence if source.startswith(PREFIX)]
    assert reports and len(reports)<=7
    result=answer_experiment_question('example',None,'전체 회차 클래스별 F1 비교',use_llm=False)
    assert '14개 회차 중' in result['answer']
