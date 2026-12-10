import json
import sys
from pathlib import Path

from bs4 import BeautifulSoup
from research_agent.evaluation_settings import policy, suggest
from research_agent.trial_class_comparison import render_class_comparison


def test_contextual_suggestion_requires_priority_and_respects_negation():
    result = suggest({'metric': 'Macro-F1', 'goal': 'Macro-F1과 정상·병상 이탈 F1이 중요하다. Recall은 필수가 아니다.'})
    assert result['class_metrics'] == 'f1'
    assert result['focus_classes'] == '정상, 병상 이탈'
    mapped = suggest({'label':'0=정상, 1=병상 이탈', 'success_criteria':'정상과 병상 이탈의 F1을 중점적으로 비교한다.'})
    assert mapped['focus_classes'] == '정상, 병상 이탈'
    assert 'recall' not in str(result)
    assert not suggest({'goal': '논문에서는 Recall과 RMSE를 언급했다.'})['interest_metrics']
    assert not suggest({'goal': 'Recall은 중요하지 않다.'})['class_metrics']
    assert suggest({'goal': 'MAE를 최소화한다.'})['metric'] == 'mae'


def write_trial(root, experiment, trial, metrics):
    folder = root / 'experiments' / experiment / trial
    folder.mkdir(parents=True)
    (folder / 'metrics.json').write_text(json.dumps({'trial_id':trial, **metrics}), encoding='utf-8')


def test_classification_and_regression_are_isolated_and_conditions_guard_delta(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    setting = policy({'metric':'Macro-F1', 'direction':'maximize','focus_classes':'정상, 병상 이탈', 'class_metrics':'f1'})
    for n, score, condition in [(1,.5,'a'),(2,.6,'a'),(3,.9,'b')]:
        write_trial(tmp_path, 'classification', f'trial_{n:03}', {
            'metric':'macro_f1','objective':'maximize','cv_score':score, 'personal_comparison_id':condition,
            'evaluation_display':setting, 'class_label_names':{'0':'정상','1':'병상 이탈'},
            'classification_report':{'classes':{'0':{'f1':score,'recall':.99,'precision':.8,'support':10},'1':{'f1':score}},
                                     'labels':[0,1], 'confusion_matrix':[[5,5],[4,6]]}})
    html = BeautifulSoup(render_class_comparison('classification'), 'html.parser')
    block = html.select_one('[data-compare-trial="trial_002"]')
    core = block.select_one('.class-comparison-table').get_text()
    assert 'Recall' not in core and 'recall' not in core
    assert '정상 · f1' in core and '+0.1000' in core and '개선' in core
    assert 'Recall' in block.select_one('details').get_text()
    assert '+0.3000' not in html.select_one('[data-compare-trial="trial_003"]').get_text()
    for n,score,rmse in [(1,10,14),(2,8,11)]:
        write_trial(tmp_path, 'regression', f'trial_{n:03}', {'metric':'mae','objective':'minimize','cv_score':score,
            'personal_comparison_id':'reg', 'evaluation_display':policy({'metric':'MAE','direction':'minimize','interest_metrics':'rmse|minimize'}),
            'metrics':{'rmse':rmse}})
    regression = BeautifulSoup(render_class_comparison('regression'), 'html.parser')
    core = regression.select_one('[data-compare-trial="trial_002"] .class-comparison-table').get_text()
    assert '-2.0000' in core and '-3.0000' in core and '낮을수록 좋음' in core
    assert '정상' not in core and 'F1' not in core


def test_legacy_records_do_not_read_current_names_or_intent(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    write_trial(tmp_path,'old','trial_001', {'cv_score':.5,'metric':'accuracy', 'classification_report':{'classes':{'0':{'f1':.6}}}})
    profile = tmp_path/'competitions/old/execution_profile.yaml'
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({'class_label_names':{'0':'NEW DEFINITION'}}))
    before = render_class_comparison('old')
    profile.write_text(json.dumps({'class_label_names':{'0':'CHANGED'}}))
    assert render_class_comparison('old') == before
    assert 'NEW DEFINITION' not in before and '클래스 0' in before


def test_extra_metrics_are_measured_by_framework_on_same_holdout(tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from execution_core.orchestrator import run_trial
    (tmp_path/'data').mkdir()
    (tmp_path/'data_loader.py').write_text('''def load_samples(data_dir,split):
    return [{'id':str(i),'x':i,'label':i*2} for i in range(20)] if split=='train' else []
def label_keys(): return ['label']
def submission_columns(): return ['id','label']
''')
    (tmp_path/'model.py').write_text('''def fit(samples): return None
def predict_batch(model, samples): return [{'label':s['x']*2+1} for s in samples]
''')
    result = run_trial(tmp_path,sys.executable,data_dir=tmp_path/'data',metric='mae',additional_metrics=['rmse','nonexistent'],write_submission_artifact=False)
    assert result['status'] == 'completed', result
    output = json.loads((tmp_path/'outputs/metrics.json').read_text())
    assert output['cv_score'] == 1 and output['metrics']['rmse'] == 1
    assert output['unmeasured_metrics'] == ['nonexistent']
    assert not (tmp_path/'outputs/submission.csv').exists()
