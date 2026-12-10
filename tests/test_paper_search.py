import json
from bs4 import BeautifulSoup
from test_paper_request_editor import paper
from research_agent.paper_modal import composer,shell,detail
from research_agent.paper_request_editor import create_request,load_draft
from research_agent import paper_proposal


def test_single_input_autonomous_context_and_deduplication(paper):
    root,experiment,_=paper
    form={'mode':['autonomous'],'competition':[experiment],'draft_revision':['0'],'question':['Improve minority class recognition']}
    html=BeautifulSoup(composer(experiment),'html.parser')
    assert len(html.select('textarea'))==1 and len(html.select('select'))==1 and not html.select('input[type=file]')
    assert '논문 검색' in shell(experiment)
    first,draft=create_request(experiment,form)
    form['draft_revision']=[str(draft['revision'])]
    assert create_request(experiment,form)[0]==first
    row=json.loads(paper_proposal.proposal_path(experiment,first).read_text(encoding='utf-8'))
    assert row['mode']=='autonomous' and row['baseline']=='trial_001'
    assert row['declared']['axis']['current_axis']['id']=='research_strategy'
    assert any(x['id']=='O-search-context' for x in row['declared']['observations'])
    assert all(x.get('verification') for x in row['declared']['observations'])
    assert row['declared']['attachments']==[]
    assert load_draft(experiment)['fields']['question']=='Improve minority class recognition'
    assert '추가 조사 요청' in detail(experiment,first) and '보류' in detail(experiment,first)


def test_autonomous_mode_honors_an_explicitly_selected_method(paper):
    root,experiment,_=paper
    form={'mode':['autonomous'],'competition':[experiment],'draft_revision':['0'],
          'question':['Find transformer architectures replacing the current model'],'method':['model_architecture']}
    key,_=create_request(experiment,form)
    row=json.loads(paper_proposal.proposal_path(experiment,key).read_text(encoding='utf-8'))
    assert row['declared']['axis']['current_axis']['id']=='model_architecture'


def test_autonomous_mode_rejects_an_unknown_method_and_falls_back(paper):
    root,experiment,_=paper
    form={'mode':['autonomous'],'competition':[experiment],'draft_revision':['0'],
          'question':['Improve minority class recognition'],'method':['not_a_real_method']}
    key,_=create_request(experiment,form)
    row=json.loads(paper_proposal.proposal_path(experiment,key).read_text(encoding='utf-8'))
    assert row['declared']['axis']['current_axis']['id']=='research_strategy'


def test_search_records_do_not_rewrite_next_plan_or_old_requests(paper):
    root,experiment,manual=paper
    old,draft=create_request(experiment,manual)
    old_path=paper_proposal.proposal_path(experiment,old);before=old_path.read_bytes()
    plan=root/'app/experiments'/experiment/'trial_002/demo_experiment_plan.json';plan_before=plan.read_bytes()
    create_request(experiment,{'mode':['autonomous'],'draft_revision':[str(draft['revision'])],'question':['Explore other model families']})
    assert old_path.read_bytes()==before and plan.read_bytes()==plan_before


def test_result_uses_real_service_reason_resources_and_candidate_records(paper):
    _,experiment,form=paper
    key,_=create_request(experiment,form)
    path=paper_proposal.proposal_path(experiment,key)
    row=json.loads(path.read_text(encoding='utf-8'))
    row.update(mode='autonomous',selection_reason='Recorded selection reason',search_outcomes=[{'outcome':'excluded','reason':'Recorded exclusion'}],
               review_card={'plan':{'proposed_change':'Selected idea','fixed_conditions':['Same split']},
                            'trial_value':{'cost_and_feasibility':'Recorded compute requirement'}})
    paper_proposal._write(path,row)
    html=detail(experiment,key)
    assert all(value in html for value in ['Recorded selection reason','Recorded exclusion','Recorded compute requirement','Same split'])


def test_plan_action_prepares_and_links_without_training(paper):
    import http.client,threading,time
    from types import SimpleNamespace
    from unittest.mock import patch
    from urllib.parse import urlencode
    from research_agent import desktop_app
    root,experiment,_=paper
    key,_=create_request(experiment,{'mode':['autonomous'],'draft_revision':['0'],'question':['Explore robust learning']})
    path=paper_proposal.proposal_path(experiment,key)
    row=json.loads(path.read_text(encoding='utf-8'));row.update(status='completed',request_id='PR-'+'b'*16)
    paper_proposal._write(path,row)
    def worker(command,**kwargs):
        assert command==['fixture','draft']
        record=json.loads(path.read_text(encoding='utf-8'))
        record['draft']={'paper':{'id':'P-fixture','filename':'fixture.pdf'},
            'source_evidence':[{'page':1,'evidence_id':'E-fixture'}],
            'declared_change':{'target_element':'requested_method','before':record['declared']['axis']['elements'][0]['value'],
                               'after':'new fixture method','fixed_element_ids':['evaluation_protocol']},
            'plan':{'proposed_change':'fixture change','comparison':'same split','success_rule':'improve score','reject_rule':'no gain','missing_prerequisites':[]}}
        paper_proposal._write(path,record)
        return SimpleNamespace(returncode=0)
    with patch.object(paper_proposal,'worker_command',return_value=(['fixture','draft'],{})), \
         patch.object(desktop_app,'subprocess',SimpleNamespace(run=worker,CREATE_NO_WINDOW=0)),desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        try:
            client.request('POST','/_desktop/paper-action',body=urlencode({'competition':experiment,'proposal':key,'action':'draft'}),
                headers={'Cookie':f'{server.cookie_name}={server.access_token}','Origin':f'http://127.0.0.1:{server.server_port}',
                         'Content-Type':'application/x-www-form-urlencoded','X-Paper-Modal':'1'})
            response=client.getresponse();response.read();assert response.status==200
            for _ in range(100):
                try:
                    if json.loads(path.read_text(encoding='utf-8')).get('selection')=='adopt':break
                except (PermissionError,FileNotFoundError):
                    # A background atomic replacement may briefly deny a
                    # Windows read. Preserve the existing bounded poll.
                    pass
                time.sleep(.02)
            assert json.loads(path.read_text(encoding='utf-8'))['selection']=='adopt'
            next_trial=root/'app/experiments'/experiment/'trial_002'
            assert json.loads((next_trial/'demo_experiment_plan.json').read_text())['paper_proposal_id']==key
            assert not (next_trial/'workspace_run.json').exists() and not (next_trial/'metrics.json').exists()
        finally:client.close();server.shutdown();thread.join(timeout=5)
