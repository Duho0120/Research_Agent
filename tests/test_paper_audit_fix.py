import json,copy,os
from pathlib import Path
from unittest.mock import patch
import pytest
from bs4 import BeautifulSoup
from test_paper_request_editor import paper
from research_agent import paper_proposal as proposals
from research_agent.paper_request_editor import create_request,load_draft
from research_agent.paper_search_context import build,encoded_size,relevance
from research_agent.paper_transport import project_call
from research_agent.paper_run_status import health
from research_agent.paper_modal import detail,history


def form(question='find skeleton ROI methods',revision=0,**kw):
    return {'mode':['autonomous'],'draft_revision':[str(revision)],'question':[question],**kw}


def test_large_history_uses_all_time_best_without_truncating_json(paper):
    root,comp,_=paper;folder=root/'app/experiments'/comp
    m=json.loads((folder/'trial_001/metrics.json').read_text(encoding='utf-8'));m['cv_score']=.98
    (folder/'trial_001/metrics.json').write_text(json.dumps(m))
    for i in range(2,42):
        trial=folder/f'trial_{i:03d}';(trial/'internal').mkdir(parents=True,exist_ok=True)
        (trial/'metrics.json').write_text(json.dumps({**m,'cv_score':.5,'classification_report':{'classes':{str(n):{'f1':.5} for n in range(150)}}}))
        (trial/'internal/decision_card.json').write_text(json.dumps({'unused_raw_history':'한글'*20000}))
    with patch('research_agent.personal_trial_context.same_evaluation_conditions',return_value=True):
        fields=build(comp,'find skeleton ROI methods')
        key,_=create_request(comp,form())
    assert fields['baseline']=='trial_001'
    assert encoded_size(fields['brief'])<=10000
    assert fields['brief']['selection']['omitted_history']>=35
    record=json.loads(proposals.proposal_path(comp,key).read_text(encoding='utf-8'))
    context=next(o for o in record['declared']['observations'] if o['id']=='O-search-context')
    assert json.loads(context['statement'])['context_version']==2
    assert 'unused_raw_history' not in context['statement']


def test_projection_deduplicates_only_identical_observations_and_retains_sources():
    observation={'id':'O-search-context','statement':json.dumps({'goal':'정상·병상 이탈','history':[{'trial':'trial_001','score':.8}]},ensure_ascii=False),'source_ref':'saved','status':'reported'}
    unique={'id':'unique','statement':'must remain'}
    packet={'record_sha256':'sealed','snapshot':{'observations':[observation],'constraints':['fixed split']},
            'question':{'observation_refs':[copy.deepcopy(observation)]},'sources':[{'id':'E1','text':'an exact original quotation'}]}
    kwargs={'name':'need_sufficiency_review','content':[{'type':'input_text','text':json.dumps(packet,ensure_ascii=False)}],'schema':{'type':'object'},'instructions':'original'}
    before=copy.deepcopy(kwargs);result=project_call(kwargs);view=json.loads(result['content'][0]['text'])
    assert kwargs==before
    assert view['question']['observation_ids']==['O-search-context']
    assert view['snapshot']['observations'][0]['statement']['goal']=='정상·병상 이탈'
    assert view['sources']==packet['sources'] and view['snapshot']['constraints']==['fixed split']
    assert result['schema']==kwargs['schema'] and result['instructions']==kwargs['instructions']
    assert project_call(result)==result
    packet['question']['observation_refs'].append(unique);kwargs['content'][0]['text']=json.dumps(packet)
    assert 'observation_refs' in json.loads(project_call(kwargs)['content'][0]['text'])['question']


def test_invalid_legacy_context_stops_before_call():
    packet={'snapshot':{'observations':[{'id':'O-search-context','statement':'{"goal":'}]},'question':{}}
    with pytest.raises(ValueError,match='requires_rebuild'):
        project_call({'name':'need_sufficiency_review','content':[{'type':'input_text','text':json.dumps(packet)}]})


def test_unrelated_regression_source_does_not_become_pose_evidence():
    assert not relevance('skeleton transformer ROI bed exit','Random Search GradientBoostingRegressor and Voting ensemble')['accepted']
    assert relevance('skeleton transformer ROI bed exit','Skeleton transformer with ROI conditioning')['accepted']
    assert not relevance('research methods data models','research data models')['accepted']


def test_unchanged_input_limit_has_no_resume_action(paper):
    _,comp,_=paper;key,_=create_request(comp,form());path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'));row.update(status='needs_input',context_version=1,diagnostic={'code':'input_limit'},preflight={'input_bytes':93669,'input_limit':60000})
    proposals._write(path,row)
    assert not health(row)['resumable']
    html=BeautifulSoup(detail(comp,key),'html.parser')
    assert '93,669 / 60,000' in html.text
    assert html.select_one('[data-paper-rebuild]')
    assert not html.select_one('[name=action][value=resume]')
    with patch('research_agent.paper_proposal.worker_command',side_effect=AssertionError('must not spawn')):
        proposals.run(comp,key,'resume')
    assert json.loads(path.read_text(encoding='utf-8'))['status']=='needs_input'


def test_explicit_followup_uses_selected_parent_not_latest(paper):
    _,comp,_=paper
    a,draft=create_request(comp,form('first direction'))
    b,draft=create_request(comp,form('different latest direction',draft['revision']))
    c,_=create_request(comp,form('follow up first',draft['revision'],followup_parent=[a]))
    row=json.loads(proposals.proposal_path(comp,c).read_text(encoding='utf-8'))
    assert row['parent_proposal']==a and row['followup_of']==a and row['relation']=='followup'
    assert b!=a


def test_history_groups_same_topic_and_preserves_manual_record(paper):
    _,comp,manual=paper
    a,draft=create_request(comp,manual)
    b,_=create_request(comp,form(manual['question'][0],draft['revision']))
    html=BeautifulSoup(history(comp),'html.parser')
    assert len(html.select('.paper-request-group'))==1
    assert {n['data-paper-proposal'] for n in html.select('[data-paper-proposal]')}=={a,b}


def test_runtime_model_is_reported_as_observed_not_registration_intent(paper):
    root,comp,_=paper;folder=root/'app/experiments'/comp/'trial_001'
    metrics=json.loads((folder/'metrics.json').read_text(encoding='utf-8'));metrics['attempt_id']='actual'
    (folder/'metrics.json').write_text(json.dumps(metrics))
    (folder/'internal/executed_trial_facts.json').write_text(json.dumps({'model':{'estimator':'MeasuredTransformer','evidence':'execution_observation'}}))
    (folder/'internal/execution_observation.json').write_text(json.dumps({'status':'completed','attempt_id':'actual','tasks':[
        {'observed':{'preprocessing':'ROI relative coordinates','input_features':['x','y','confidence'],'model_name':'MeasuredTransformer'}}]}))
    actual=build(comp)['brief']['current_execution']
    assert actual['model']['estimator']=='MeasuredTransformer'
    assert actual['observed_settings']['preprocessing']=='ROI relative coordinates'
    assert actual['verification']=='attempt_bound_execution'


def test_policy_preflight_is_measured_and_never_calls_provider(tmp_path):
    from research_agent.paper_transport import policy_provider
    from research_knowledge.paper_budget import PolicyProvider,PaperBudget
    from research_knowledge.store import Store
    from research_knowledge.paper_service import Pause
    class Provider:
        model='gpt-5.5';max_output_tokens=4000
        def json_call(self,**kw):raise AssertionError('no API calls')
    reports=[];guard=policy_provider(PolicyProvider,Provider(),PaperBudget('test-only',ledger=Store(tmp_path/'ledger')),reports.append)
    with pytest.raises(Pause):guard.preflight(name='huge',content=[{'type':'input_text','text':'가'*90000}],schema={},instructions='')
    assert reports[-1]['code']=='input_limit' and reports[-1]['input_bytes']>250000
    # A budget-only preflight block re-raises ValueError (not Pause) so the Knowledge
    # service's own stage code can verify nothing was actually called before un-sticking
    # its one-shot retry guard; see service_runtime.execute's budget-keyword handling.
    with pytest.raises(ValueError):guard.preflight(name='budget',content=[{'type':'input_text','text':'a'*50000}],schema={},instructions='')
    assert reports[-1]['code']=='budget_limit'


def test_server_rejects_unchanged_oversize_resume_without_worker(paper):
    import http.client,threading
    from urllib.parse import urlencode
    from research_agent.desktop_app import create_server
    _,comp,_=paper;key,_=create_request(comp,form());path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'));row.update(status='needs_input',diagnostic={'code':'input_limit'})
    proposals._write(path,row);before=path.read_bytes()
    with patch.object(proposals,'worker_command',side_effect=AssertionError('must not spawn')),create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        try:
            client.request('POST','/_desktop/paper-action',body=urlencode({'competition':comp,'proposal':key,'action':'resume'}),
                headers={'Cookie':f'{server.cookie_name}={server.access_token}','Origin':f'http://127.0.0.1:{server.server_port}','X-Paper-Modal':'1','Content-Type':'application/x-www-form-urlencoded'})
            response=client.getresponse();response.read();assert response.status==409
        finally:client.close();server.shutdown()
    assert path.read_bytes()==before
