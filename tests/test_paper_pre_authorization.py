import http.client
import json
import os
import threading
from unittest.mock import patch
from urllib.parse import urlencode

from bs4 import BeautifulSoup

from test_paper_request_editor import paper
from research_agent import paper_proposal as proposals, desktop_app
from research_agent.paper_request_editor import create_request
from research_agent.paper_modal import detail
from research_agent import paper_pre_authorization as pre_auth


def form(question='find skeleton ROI methods',revision=0,**kw):
    return {'mode':['autonomous'],'draft_revision':[str(revision)],'question':[question],**kw}


def _policy():
    return {'per_request_krw':700,'daily_krw':5000,'model':'gpt-5.5'}


def test_no_pre_authorization_by_default(paper):
    _,comp,_=paper
    assert pre_auth.active(comp,_policy()) is None


def test_grant_requires_a_note(paper):
    _,comp,_=paper
    import pytest
    with pytest.raises(ValueError):
        pre_auth.grant(comp,_policy(),note='   ')


def test_grant_is_scope_specific_and_revocable(paper):
    _,comp,_=paper
    record=pre_auth.grant(comp,_policy(),note='연구자 승인')
    assert record['granted_by']=='researcher'
    assert pre_auth.active(comp,_policy())==record
    # A different cost/model scope must not reuse this grant.
    assert pre_auth.active(comp,{**_policy(),'daily_krw':9000}) is None
    assert pre_auth.active(comp,{**_policy(),'model':'gpt-6'}) is None
    pre_auth.revoke(comp)
    assert pre_auth.active(comp,_policy()) is None
    # Revoking twice must not raise.
    pre_auth.revoke(comp)


def test_investigate_checkbox_hidden_once_pre_authorized_and_revoke_button_shown(paper):
    _,comp,_=paper
    key,_=create_request(comp,form())
    path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'))
    row.update(status='awaiting_external_approval',request_id='PR-fixture',lookup_scope={'sources':[],'historical_context':[]})
    proposals._write(path,row)

    html=BeautifulSoup(proposals.render_proposals(comp,key),'html.parser')
    assert html.select_one('[name=pre_authorize]')
    assert not html.select_one('[name=action][value=revoke_pre_authorization]')

    pre_auth.grant(comp,_policy(),note='연구자 승인')
    html=BeautifulSoup(proposals.render_proposals(comp,key),'html.parser')
    assert not html.select_one('[name=pre_authorize]')
    assert html.select_one('[name=action][value=revoke_pre_authorization]')


def test_malformed_authorization_file_is_treated_as_inactive(paper):
    _,comp,_=paper
    path=pre_auth._path(comp)
    path.parent.mkdir(parents=True,exist_ok=True)
    for broken in ('null','[]','{"scope":%s}'%json.dumps(_policy()),
                   json.dumps({'scope':_policy(),'granted_by':'researcher','granted_at':'','note':'x'})):
        path.write_text(broken,encoding='utf-8')
        assert pre_auth.active(comp,_policy()) is None


def _paper_action_client(server,competition,key):
    client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
    origin=f'http://127.0.0.1:{server.server_port}'
    headers={'Cookie':f'{server.cookie_name}={server.access_token}','Origin':origin,
             'Content-Type':'application/x-www-form-urlencoded','X-Paper-Modal':'1'}
    def action(name,extra=None):
        client.request('POST','/_desktop/paper-action',
                       body=urlencode(dict(competition=competition,proposal=key,action=name)|dict(extra or {})),
                       headers=headers)
        response=client.getresponse();return response,response.read()
    return client,action


def test_revoke_bypasses_the_subprocess_lock(paper):
    _,comp,_=paper
    key,_=create_request(comp,form())
    path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'));row['status']='awaiting_external_approval'
    proposals._write(path,row)
    pre_auth.grant(comp,_policy(),note='연구자 승인')
    with desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client,action=_paper_action_client(server,comp,key)
        other=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        try:
            with patch.object(proposals,'worker_command',
                               return_value=(['python','-c','import time;time.sleep(1.0)'],dict(os.environ))):
                origin=f'http://127.0.0.1:{server.server_port}'
                headers={'Cookie':f'{server.cookie_name}={server.access_token}','Origin':origin,
                         'Content-Type':'application/x-www-form-urlencoded','X-Paper-Modal':'1'}
                other.request('POST','/_desktop/paper-action',
                              body=urlencode(dict(competition=comp,proposal=key,action='investigate',consent='yes')),
                              headers=headers)
                busy_response=other.getresponse();busy_response.read()
                assert busy_response.status==200  # dispatched; the subprocess lock is now held
                import time;time.sleep(0.2)
                # Revocation must still succeed while that worker subprocess is running.
                response,body=action('revoke_pre_authorization')
                assert response.status==200 and json.loads(body)['ok']
                assert pre_auth.active(comp,_policy()) is None
        finally:
            client.close();other.close();server.shutdown();thread.join(timeout=5)


def test_unchecked_resubmission_clears_a_stale_pending_flag(paper):
    _,comp,_=paper
    key,_=create_request(comp,form())
    path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'))
    row.update(status='awaiting_external_approval',pending_pre_authorize=True)  # stale leftover
    proposals._write(path,row)
    with desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client,action=_paper_action_client(server,comp,key)
        try:
            with patch.object(proposals,'worker_command',return_value=(['python','-c','pass'],dict(os.environ))):
                response,_=action('investigate',{'consent':'yes'})  # pre_authorize checkbox left unchecked
            assert response.status in (200,302)
        finally:
            client.close();server.shutdown();thread.join(timeout=5)
    assert json.loads(path.read_text(encoding='utf-8')).get('pending_pre_authorize') is False


def test_write_failure_releases_the_lock_instead_of_wedging_it(paper):
    _,comp,_=paper
    key,_=create_request(comp,form())
    path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'));row['status']='awaiting_external_approval'
    proposals._write(path,row)
    with desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client,action=_paper_action_client(server,comp,key)
        try:
            with patch.object(proposals,'worker_command',return_value=(['python','-c','pass'],dict(os.environ))), \
                 patch.object(proposals,'_write',side_effect=PermissionError('write denied')):
                response,_=action('investigate',{'consent':'yes'})
                assert response.status==400
            # The lock must have been released on that failure - a later action is not stuck behind it.
            response,body=action('revoke_pre_authorization')
            assert response.status==200 and json.loads(body)['ok']
        finally:
            client.close();server.shutdown();thread.join(timeout=5)


def test_revoke_during_a_checked_submission_cannot_be_resurrected(paper):
    _,comp,_=paper
    generation_before=pre_auth.generation(comp)
    pre_auth.revoke(comp)  # researcher cancels before the delayed worker gets to grant_if_current
    assert pre_auth.generation(comp)==generation_before+1
    result=pre_auth.grant_if_current(comp,_policy(),note='지연된 승인',expected_generation=generation_before)
    assert result is None
    assert pre_auth.active(comp,_policy()) is None
    # A submission captured AFTER the revoke must still be honoured.
    fresh=pre_auth.grant_if_current(comp,_policy(),note='새 승인',expected_generation=pre_auth.generation(comp))
    assert fresh is not None and pre_auth.active(comp,_policy())==fresh


def test_generation_fails_closed_on_corrupted_counter(paper):
    _,comp,_=paper
    assert pre_auth.generation(comp)==0  # genuinely missing counter -> 0
    gen_path=pre_auth._generation_path(comp)
    gen_path.parent.mkdir(parents=True,exist_ok=True)
    gen_path.write_text('',encoding='utf-8')  # simulates a torn/corrupted write
    import pytest
    with pytest.raises(ValueError):
        pre_auth.generation(comp)
    with pytest.raises(ValueError):
        pre_auth.grant_if_current(comp,_policy(),note='지연된 승인',expected_generation=0)
    gen_path.write_text('not-a-number',encoding='utf-8')
    with pytest.raises(ValueError):
        pre_auth.generation(comp)


def test_locked_serializes_concurrent_callers(paper):
    _,comp,_=paper
    order=[]
    def hold():
        with pre_auth.locked(comp):
            order.append('a-enter');import time;time.sleep(0.2);order.append('a-exit')
    t=threading.Thread(target=hold);t.start()
    import time;time.sleep(0.05)
    with pre_auth.locked(comp):
        order.append('b-enter')
    t.join(timeout=5)
    assert order==['a-enter','a-exit','b-enter']


def test_auto_granted_note_is_shown_without_expanding_details(paper):
    _,comp,_=paper
    key,_=create_request(comp,form())
    path=proposals.proposal_path(comp,key)
    row=json.loads(path.read_text(encoding='utf-8'))
    row.update(status='awaiting_review',auto_granted=True)
    proposals._write(path,row)
    html=BeautifulSoup(detail(comp,key),'html.parser')
    assert '자동으로' in html.text
