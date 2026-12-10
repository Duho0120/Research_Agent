import json
from pathlib import Path
from bs4 import BeautifulSoup
import pytest
from research_agent.trial_compute_view import render_model_compute


@pytest.fixture
def record(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    def add(number,score,*,hybrid=False,condition='same',objective='maximize',status='completed',name='SkeletonSTGCN'):
        folder=tmp_path/'experiments/example'/f'trial_{number:03}'
        attempt=folder/'internal/execution/attempt';attempt.mkdir(parents=True)
        (folder/'internal/execution_observation.json').write_text(json.dumps({'status':status,'attempt_directory':str(attempt)}))
        (attempt/'pipeline_summary.json').write_text(json.dumps({'class_name':name,'fit_seconds':100+number,
            'inference_seconds':number/10,'parameter_count':1000+number,'peak_memory_bytes':number*1024**2}))
        (folder/'metrics.json').write_text(json.dumps({'trial_id':folder.name,'cv_score':score,'metric':'macro_f1' if objective=='maximize' else 'mae',
            'objective':objective,'personal_comparison_id':condition}))
        snapshot=folder/'internal/code_snapshot';snapshot.mkdir()
        (snapshot/'model.py').write_text(f'class {name}:\n    def __init__(self):\n        self.backbone=nn.Conv2d(3,32,1)\n'+
            ('        self.encoder=nn.TransformerEncoder(None,1)\n' if hybrid else ''))
    return add


def visible_rows(html):
    return [row for row in BeautifulSoup(html,'html.parser').select('tbody tr') if not row.has_attr('hidden')]


def test_best_per_architecture_same_class_hybrid_separate(record):
    record(3,.6235);record(4,.6151);record(6,.6363);record(7,.6578,hybrid=True)
    html=render_model_compute('example');rows=visible_rows(html)
    assert len(rows)==2
    assert 'trial_006' in rows[0].get_text() and 'ST-GCN' in rows[0].get_text()
    assert 'trial_007' in rows[1].get_text() and 'ST-GCN + Transformer' in rows[1].get_text()
    assert '106' not in rows[1].get_text() # no borrowing of training time from the other row
    assert '0.6363' in rows[0].get_text() and '1006' not in rows[1].get_text()
    soup=BeautifulSoup(html,'html.parser')
    assert len(soup.select('tbody tr'))==4 # full history preserved, hidden by default
    assert not soup.select_one('[data-model-compute-extra]').has_attr('checked')
    assert all(cell.has_attr('hidden') for cell in soup.select('[data-compute-extra]'))


def test_different_conditions_and_failed_attempts_are_not_promoted(record):
    record(1,.9);record(2,.4,condition='new-data');record(3,.99,status='failed')
    rows=visible_rows(render_model_compute('example'))
    assert len(rows)==2
    assert '평가 조건' in rows[0].get_text()
    assert all('trial_003' not in row.get_text() for row in rows)


def test_regression_minimize_chooses_lowest_and_its_own_compute(record):
    record(1,2,objective='minimize',name='Regressor');record(2,3,objective='minimize',name='Regressor')
    rows=visible_rows(render_model_compute('example'))
    assert len(rows)==1 and 'trial_001' in rows[0].get_text()
    assert 'mae' in rows[0].get_text() and '↓' in rows[0].get_text()
    assert '1분 41초' in rows[0].get_text()
