import json
from pathlib import Path
from unittest.mock import patch

import pytest
from bs4 import BeautifulSoup
from test_paper_request_editor import paper
from research_agent import paper_proposal as proposals
from research_agent.paper_request_editor import create_request,load_draft
from research_agent.paper_search_entry import offer
from research_agent.paper_modal import composer


def automatic(experiment, revision=0, question=''):
    return {'mode':['autonomous'],'competition':[experiment],
            'draft_revision':[str(revision)],'question':[question]}


def saved(experiment,key,**updates):
    path=proposals.proposal_path(experiment,key)
    row=json.loads(path.read_text(encoding='utf-8'));row.update(updates)
    proposals._write(path,row)
    return path,row


def test_empty_direction_uses_current_goal_without_api_or_plan_mutation(paper):
    root,experiment,_=paper
    plan=root/'app/experiments'/experiment/'trial_002/demo_experiment_plan.json'
    before=plan.read_bytes()
    with patch('research_agent.agents.code_writer_adapter.create_llm_client',side_effect=AssertionError('must not call')):
        key,draft=create_request(experiment,automatic(experiment))
    row=json.loads(proposals.proposal_path(experiment,key).read_text(encoding='utf-8'))
    assert '검증용 실험' in row['declared']['question']
    assert row['research_direction'] and row['search_context_key']
    assert load_draft(experiment)['fields']['question']==''
    assert plan.read_bytes()==before
    assert create_request(experiment,automatic(experiment,draft['revision']))[0]==key
    html=BeautifulSoup(composer(experiment),'html.parser')
    assert len(html.select('textarea'))==1 and not html.select('textarea[required]')
    assert len(html.select('select'))==1 and not html.select('input[type=file]')
    assert '이번에 조사할 방향' in html.text and '이 방향으로 검색' in html.text


@pytest.mark.parametrize('status,action',[('proposed','prepare'),('paused','continue'),('needs_budget','view'),('needs_input','view')])
def test_saved_search_can_resume_without_new_request(paper,status,action):
    _,experiment,_=paper
    key,_=create_request(experiment,automatic(experiment))
    path,_=saved(experiment,key,status=status)
    before=path.read_bytes();entry=offer(experiment)
    assert entry['proposal']==key and entry['action']==action
    assert path.read_bytes()==before
    html=BeautifulSoup(composer(experiment),'html.parser')
    if action=='view':assert html.select_one('[data-paper-proposal]')['data-paper-proposal']==key
    else:assert html.select_one('[data-paper-resume]')['data-paper-resume']==key


@pytest.mark.parametrize('status',['awaiting_external_approval','awaiting_review','running','needs_recovery'])
def test_approval_and_uncertain_running_states_are_view_only(paper,status):
    _,experiment,_=paper
    key,_=create_request(experiment,automatic(experiment))
    saved(experiment,key,status=status)
    entry=offer(experiment)
    assert entry['action']=='view' and entry['proposal']==key
    assert not BeautifulSoup(composer(experiment),'html.parser').select('[data-paper-resume]')


def test_changed_results_preserve_old_search_and_prepare_new_context(paper):
    root,experiment,_=paper
    key,draft=create_request(experiment,automatic(experiment))
    old,_=saved(experiment,key,status='paused');before=old.read_bytes()
    metrics=root/'app/experiments'/experiment/'trial_001/metrics.json'
    row=json.loads(metrics.read_text());row['cv_score']=.7;metrics.write_text(json.dumps(row))
    entry=offer(experiment)
    assert not entry.get('proposal') and '바뀌었습니다' in entry['notice']
    new,_=create_request(experiment,automatic(experiment,draft['revision']))
    assert new!=key and old.read_bytes()==before


def test_completed_search_creates_deduplicated_followup(paper):
    _,experiment,_=paper
    key,draft=create_request(experiment,automatic(experiment))
    old,_=saved(experiment,key,status='completed',review_card={'idea':{'title':'prior method'}})
    before=old.read_bytes()
    next_key,next_draft=create_request(experiment,automatic(experiment,draft['revision']))
    assert next_key!=key
    row=json.loads(proposals.proposal_path(experiment,next_key).read_text(encoding='utf-8'))
    assert row['followup_of']==key and 'prior method' in json.dumps(row['declared']['observations'])
    assert create_request(experiment,automatic(experiment,next_draft['revision']))[0]==next_key
    assert old.read_bytes()==before


def test_unresumable_needs_input_does_not_block_a_fresh_followup(paper):
    """A needs_input stop whose reason is not actually resumable (e.g. an oversized-input stop,
    which explicitly calls for a narrower new request, not a retry) must not be reused forever -
    only a genuinely resumable needs_input (credentials) should be, matching offer()'s own check.
    search_context_key depends on experiment state, not the free-form question text, so a follow-up
    (same state, reworded question - the real "추가 조사 요청" flow) still matches the old search_key
    and would have been silently folded back into the stuck needs_input proposal before this fix."""
    _,experiment,_=paper
    key,draft=create_request(experiment,automatic(experiment))
    old,_=saved(experiment,key,status='needs_input');before=old.read_bytes()
    form=automatic(experiment,draft['revision']);form['followup_parent']=[key]
    next_key,_=create_request(experiment,form)
    assert next_key!=key and old.read_bytes()==before


def test_held_search_is_not_suggested_for_resume(paper):
    _,experiment,_=paper
    key,_=create_request(experiment,automatic(experiment))
    saved(experiment,key,status='paused',research_hold=True)
    assert not offer(experiment).get('proposal')


def test_legacy_autonomous_request_is_read_without_migration(paper):
    _,experiment,_=paper
    key,_=create_request(experiment,automatic(experiment,question='existing direction'))
    path,row=saved(experiment,key,status='paused')
    row.pop('search_context_key');proposals._write(path,row);before=path.read_bytes()
    assert offer(experiment)['proposal']==key
    assert path.read_bytes()==before
