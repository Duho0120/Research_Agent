import json
from bs4 import BeautifulSoup
from research_agent.trial_class_comparison import render_class_comparison


def test_all_classes_visible_without_expanding_or_requiring_recall(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    p=tmp_path/'experiments/example/trial_001';p.mkdir(parents=True)
    metrics={'trial_id':'trial_001','cv_score':.7,'metric':'macro_f1','objective':'maximize',
        'class_label_names':{'0':'정상','1':'병상 이탈','2':'배회','3':'낙상'},
        'evaluation_display':{'primary':{'key':'macro_f1','objective':'maximize'},'additional':[],
                              'focus_classes':[],'class_metrics':[]},
        'classification_report':{'classes':{str(i):{'f1':.4+i*.1,'precision':.7,'recall':.6,'support':10+i} for i in range(4)}}}
    (p/'metrics.json').write_text(json.dumps(metrics),encoding='utf-8')
    soup=BeautifulSoup(render_class_comparison('example'),'html.parser')
    overview=soup.select_one('.class-performance-overview')
    assert overview and not overview.find_parent('details')
    assert len(overview.select('tbody tr'))==4
    assert '병상 이탈' in overview.get_text() and 'F1' in overview.get_text().upper()
    assert 'Recall' not in overview.get_text()
    assert 'Recall' in soup.select_one('[data-evaluation-detail]').get_text()


def test_regression_does_not_get_class_performance(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    p=tmp_path/'experiments/example/trial_001';p.mkdir(parents=True)
    (p/'metrics.json').write_text(json.dumps({'trial_id':'trial_001','metric':'mae','cv_score':2,'objective':'minimize'}))
    assert 'class-performance-overview' not in render_class_comparison('example')
