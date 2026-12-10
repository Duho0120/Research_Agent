import http.client
import json
from pathlib import Path
import threading
from urllib.parse import urlencode
from unittest.mock import patch

import pytest
from bs4 import BeautifulSoup
from research_agent import simple_yaml, paper_proposal as proposals, desktop_app
from research_agent.paper_request_editor import load_draft,save_draft,upload_pdfs,create_request,adopt_manual,target_trial
from research_agent.paper_modal import composer,detail,panel


@pytest.fixture
def paper(tmp_path_factory,monkeypatch):
    root=tmp_path_factory.mktemp('paper')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(root/'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(root/'runtime'))
    monkeypatch.setenv('RESEARCH_AGENT_PAPER_REVIEW_ROOT',str(root/'review'))
    monkeypatch.setenv('RESEARCH_AGENT_DESKTOP_PAPER','1')
    monkeypatch.setenv('RESEARCH_AGENT_PAPER_APP_SOURCE',str(Path.cwd()))
    competition='review-fixture'
    simple_yaml.dump({'competition':{'name':competition,'topic':'검증용 실험','metric':'macro_f1','objective':'maximize'},
        'current_state':{'active_trial':'trial_001','best_trial':{'trial_id':'trial_001','cv_score':.58}},
        'strategy':{'current_focus':'class imbalance'}},root/'app/competitions'/competition/'state.yaml')
    trial=root/'app/experiments'/competition/'trial_001';trial.mkdir(parents=True)
    (trial/'metrics.json').write_text(json.dumps({'metric':'macro_f1','objective':'maximize','cv_score':.58,'split':{'seed':42}}))
    code=trial/'internal/code_snapshot';code.mkdir(parents=True);(code/'model.py').write_text('def fit(samples): return None\n')
    following=trial.parent/'trial_002';following.mkdir();(following/'demo_experiment_plan.json').write_text(json.dumps({'status':'ready','source_trial_id':'trial_001'}))
    form={key:[value] for key,value in {'competition':competition,'draft_revision':'0','question':'소수 클래스의 F1을 어떻게 개선할까?',
        'problem':'정상·병상 이탈의 F1이 낮다.','source_hint':'ST-GCN class imbalance','method':'loss_objective',
        'before':'가중치 없는 교차엔트로피','fixed':'동일한 데이터와 검증 시나리오 유지','success':'Macro-F1과 정상·병상 이탈 F1 확인',
        'baseline':'trial_001','attachments':'[]'}.items()}
    return root,competition,form


def test_manual_mode_observations_include_verification(paper):
    root,competition,form=paper
    key,_=create_request(competition,form)
    record=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    assert record['declared']['observations'] and all(o.get('verification') for o in record['declared']['observations'])


def test_draft_persists_request_deduplicates_and_does_not_change_plan(paper):
    root,competition,form=paper
    path=root/'app/experiments'/competition/'trial_002/demo_experiment_plan.json';before=path.read_bytes()
    draft=save_draft(competition,form)
    assert load_draft(competition)['fields']['question']==form['question'][0]
    form['draft_revision']=[str(draft['revision'])]
    key,submitted=create_request(competition,form)
    assert create_request(competition,form)[0]==key
    record=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    assert record['origin']=='researcher' and record['status']=='proposed'
    assert record['declared']['axis']['allowed_targets']==['requested_method']
    assert path.read_bytes()==before
    assert '연구자 직접 요청' in detail(competition,key)
    with pytest.raises(ValueError,match='다른 창'):
        save_draft(competition,{**form,'draft_revision':['0'],'question':['different']})


def test_pdf_upload_copies_and_keeps_submitted_attachment_after_draft_removal(paper):
    root,competition,form=paper
    data=b'%PDF-1.4\nfixture\n%%EOF'
    draft=upload_pdfs(competition,[('paper.pdf',data),('paper.pdf',data+b'\n')])
    assert len(draft['uploads'])==2
    assert len({row['path'] for row in draft['uploads']})==2
    form.update(draft_revision=[str(draft['revision'])],attachments=[json.dumps(draft['fields']['attachments'])])
    key,submitted=create_request(competition,form)
    form.update(draft_revision=[str(submitted['revision'])],attachments=['[]'])
    save_draft(competition,form)
    record=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    assert len(record['declared']['attachments'])==2
    assert all(Path(row['path']).exists() for row in record['declared']['attachments'])
    with pytest.raises(ValueError,match='PDF 파일만'):
        upload_pdfs(competition,[('code.py',b'not a pdf')])


def test_manual_context_becomes_stale_when_baseline_changes(paper):
    root,competition,form=paper
    key,_=create_request(competition,form)
    record=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    proposals._reader(record)(record['declared']['experiment_id'])
    metrics=root/'app/experiments'/competition/'trial_001/metrics.json'
    row=json.loads(metrics.read_text());row['cv_score']=.7;metrics.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='달라졌습니다'):
        proposals._reader(record)(record['declared']['experiment_id'])


def test_real_knowledge_preparation_never_calls_external_provider(paper):
    root,competition,form=paper
    from research_knowledge.paper_budget import PaperBudget
    from research_knowledge.store import Store
    ledger=Store(root/'isolated-ledger')
    key,_=create_request(competition,form)
    with patch('research_knowledge.paper_budget.PaperBudget',side_effect=lambda key:PaperBudget(key,ledger=ledger)), \
         patch('research_knowledge.analysis.OpenAIProvider') as provider:
        proposals.run(competition,key,'prepare')
        provider.assert_not_called()
    row=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    assert row['status']=='awaiting_external_approval'
    report=root/'review'/competition/'reports'/(row['request_id']+'.md')
    assert '호출 없음' in report.read_text(encoding='utf-8')
    from research_knowledge import paper_service
    assert paper_service.checked(Store(report.parent.parent),row['request_id'])['external_grant'] is None
    assert '외부 조사 승인' in detail(competition,key)


def test_modal_route_and_create_keep_dashboard_navigation(paper):
    _,competition,form=paper
    with desktop_app.create_server() as server:
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        headers={'Cookie':f'{server.cookie_name}={server.access_token}'}
        try:
            client.request('GET','/_desktop/paper-panel?'+urlencode({'competition':competition}),headers=headers)
            response=client.getresponse();body=json.loads(response.read().decode('utf-8'))
            assert response.status==200 and '추가로 원하는 방향이 있나요?' in body['composer']
            client.request('POST','/_desktop/paper-create',body=urlencode({key:value[0] for key,value in form.items()}),
                           headers=headers|{'Content-Type':'application/x-www-form-urlencoded'})
            response=client.getresponse();created=json.loads(response.read().decode('utf-8'))
            assert response.status==200 and created['ok'] and response.getheader('Location') is None
            page=desktop_app.personal_page(f'<html><head></head><body><input id="current-competition" value="{competition}"><nav class="dashboard-actions"><a href="/paper-review?competition={competition}">논문 검토 요청</a></nav><header class="dashboard-v2-title"><h1>실험</h1></header></body></html>')
            soup=BeautifulSoup(page,'html.parser')
            assert soup.select_one('button#paper-review-button[data-open-modal="paper-review-modal"]')
            assert soup.select_one('#paper-review-modal[hidden]')
        finally:
            client.close();server.shutdown();worker.join(timeout=5)


def test_manual_adoption_only_links_an_unstarted_plan(paper):
    root,competition,form=paper
    key,_=create_request(competition,form)
    path=proposals.proposal_path(competition,key)
    row=json.loads(path.read_text(encoding='utf-8'));row.update(status='completed',draft={'example':True});proposals._write(path,row)
    def select(competition,key,action):
        row=json.loads(path.read_text(encoding='utf-8'));row['selection']=action;proposals._write(path,row)
    with patch.object(proposals,'_adoption_input',return_value={}),patch.object(proposals,'select_candidate',side_effect=select):
        adopt_manual(competition,key)
    target=root/'app/experiments'/competition/'trial_002'
    assert json.loads((target/'demo_experiment_plan.json').read_text())['paper_proposal_id']==key
    (target/'workspace_run.json').write_text('{"status":"running"}')
    with pytest.raises(ValueError,match='적용 대상 회차'):
        adopt_manual(competition,key)


def test_question_html_is_escaped(paper):
    _,competition,form=paper
    form['question']=['</textarea><script>alert(1)</script>']
    save_draft(competition,form)
    html=composer(competition)
    assert '<script>alert(1)</script>' not in html and '&lt;script&gt;' in html


def test_settings_change_invalidates_manual_context(paper):
    _,competition,form=paper
    with patch('research_agent.paper_request_editor.manual_revision',return_value='input-v1'):
        key,_=create_request(competition,form)
    record=json.loads(proposals.proposal_path(competition,key).read_text(encoding='utf-8'))
    with patch('research_agent.paper_request_editor.manual_revision',return_value='input-v2'):
        with pytest.raises(ValueError,match='설정·데이터가 바뀌었습니다'):
            proposals._reader(record)(record['declared']['experiment_id'])


def test_target_preserves_started_trial_when_sqlite_cache_has_not_synced(paper):
    _,competition,_=paper
    with patch('research_agent.personal_experiment.load_registration',return_value={'status':'planned'}), \
         patch('research_agent.personal_experiment.next_settings_trial',return_value=('trial_001',None)):
        assert target_trial(competition)=='trial_002'


def test_manual_adoption_uses_existing_plan_bridge_without_training(paper):
    root,competition,form=paper
    key,_=create_request(competition,form)
    path=proposals.proposal_path(competition,key)
    record=json.loads(path.read_text(encoding='utf-8'))
    record.update(status='completed',request_id='PR-'+'a'*16,draft={
        'paper':{'id':'P-fixture','filename':'fixture.pdf'},
        'source_evidence':[{'page':4,'evidence_id':'E-fixture','quote':'Fixture only'}],
        'declared_change':{'target_element':'requested_method','before':form['before'][0],
                           'after':'클래스 가중치 교차엔트로피','fixed_element_ids':['evaluation_protocol']},
        'plan':{'proposed_change':'손실 함수 가중치만 변경', 'comparison':'같은 검증 그룹에서 비교',
                'success_rule':form['success'][0], 'reject_rule':'개선이 없으면 기각','missing_prerequisites':[]}})
    proposals._write(path,record)
    baseline=root/'app/experiments'/competition/'trial_001'
    baseline_bytes=(baseline/'metrics.json').read_bytes()
    adopt_manual(competition,key)
    from research_agent.trial_artifacts import read_trial_json
    from research_agent.demo_one_cycle import prepare_adopted_paper_plan
    target=baseline.parent/'trial_002'
    result=prepare_adopted_paper_plan(competition,'trial_002',read_trial_json(target,'demo_experiment_plan.json'))
    assert result['status']=='planned',result
    assert result['plan']['paper_adoption']['after']=='클래스 가중치 교차엔트로피'
    assert len(result['plan']['change_details'])==1
    assert 'evaluation_protocol' in result['plan']['paper_adoption']['fixed']
    assert (baseline/'metrics.json').read_bytes()==baseline_bytes
    assert not (target/'metrics.json').exists() and not (target/'workspace_run.json').exists()
    metrics=json.loads(baseline_bytes);metrics['cv_score']=.8
    (baseline/'metrics.json').write_text(json.dumps(metrics),encoding='utf-8')
    blocked=prepare_adopted_paper_plan(competition,'trial_002',result['plan'])
    assert blocked['status']=='blocked_paper_adoption'


def test_manual_skip_needs_no_worker_and_external_processing_needs_consent(paper):
    _,competition,form=paper
    key,_=create_request(competition,form)
    path=proposals.proposal_path(competition,key)
    with desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        origin=f'http://127.0.0.1:{server.server_port}'
        headers={'Cookie':f'{server.cookie_name}={server.access_token}', 'Origin':origin,
                 'Content-Type':'application/x-www-form-urlencoded','X-Paper-Modal':'1'}
        def action(name,extra=None,change=None):
            client.request('POST','/_desktop/paper-action',
                           body=urlencode(dict(competition=competition,proposal=key,action=name)|dict(extra or {})),
                           headers=headers|dict(change or {}))
            response=client.getresponse();body=response.read();return response,body
        try:
            with patch.object(proposals,'worker_command',side_effect=AssertionError('must not spawn')):
                response,_=action('skip',change={'Origin':'https://unrelated.invalid'})
                assert response.status==403
                row=json.loads(path.read_text(encoding='utf-8'));row['status']='awaiting_external_approval';proposals._write(path,row)
                response,_=action('investigate')
                assert response.status==400
                response,body=action('skip')
                assert response.status==200 and json.loads(body)['ok']
                assert response.getheader('Location') is None
                assert json.loads(path.read_text(encoding='utf-8'))['status']=='skipped'
        finally:
            client.close();server.shutdown();thread.join(timeout=5)
