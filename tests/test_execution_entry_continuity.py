"""Exercise the real saved-plan entry and planner with a fake API transport."""
import argparse
import copy
import json
import shutil
import sys
from unittest.mock import Mock, patch

import pytest

from research_agent import demo_one_cycle as planner
from research_agent import paths
from scripts import generic_workspace_auto_loop as loop
from research_agent.graph.workspace_loop_graph import WorkspaceLoopCallbacks, run_workspace_loop_graph


def options():
    return argparse.Namespace(competition='isolated',model=None,provider=None,allow_api=True,
                              trial_llm_calls=None,strategy_calls_today=None)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setattr(paths,'ROOT',tmp_path)
    monkeypatch.setattr(loop,'RUNTIME_DIR',tmp_path/'runtime')
    monkeypatch.setattr(loop,'STATE_PATH',tmp_path/'runtime/state.json')
    monkeypatch.setattr(loop,'PAUSE_REQUEST_PATH',tmp_path/'runtime/pause.request')
    return tmp_path


def write(root,trial,name,value):
    path = root/'experiments/isolated'/trial/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')
    return path


def valid_plan():
    return {'primary_change_axis':'preprocessing:offset','candidate':{'name':'offset_adjustment'},
            'execution_evidence_requirements':[{'kind':'candidate_history','axis':'preprocessing:offset'}],
            'change_verification':{'target':'Offset differs','prerequisite':'Same input values',
                'evidence_status':'supported','evidence':['Fixture inputs exist'],
                'check':['Compare predictions on the same small input set']}}


@pytest.mark.parametrize('outcome',['completed','repair_blocked','successor_blocked'])
def test_outer_graph_repairs_saved_plan_before_execution_and_propagates_successor_status(isolated,outcome):
    from execution_core import run_trial
    from research_agent.code_snapshot import save_trial_code_snapshot
    root = isolated
    workspace = root/'workspace'
    workspace.mkdir()
    (workspace/'data_loader.py').write_text(
        'def load_samples(data_dir,split):\n    assert split == "train"\n'
        '    return [{"id":i,"x":float(i),"y":float(i)*2} for i in range(20)]\n'
        'def label_keys(): return ["y"]\n')
    (workspace/'model.py').write_text('def fit(samples): return None\ndef predict(fitted,sample): return {"y":sample["x"]*2}\n')
    base = root/'experiments/isolated/trial_001'
    snapshot = save_trial_code_snapshot(base,workspace,['model.py'],allowed_paths=['model.py'])
    from research_agent.trial_base import code_base_contract
    pinned = code_base_contract('isolated','trial_001')
    write(root,'trial_002','internal/planned_code_base.json',pinned)
    malformed = valid_plan()
    malformed.update(status='ready',source_trial_id='trial_001',**pinned)
    malformed['execution_evidence_requirements']=[{'kind':'attempt_history','axis':'preprocessing:offset','fields':[]}]
    write(root,'trial_002','demo_experiment_plan.json',malformed)
    write(root,'trial_002','continuation_context.json',{})
    executed=[]
    requests=[]
    def respond(payload):
        requests.append(payload)
        plan = valid_plan()
        if outcome=='repair_blocked' or outcome=='successor_blocked' and executed:
            plan['execution_evidence_requirements']=malformed['execution_evidence_requirements']
        return {'output_text':json.dumps(plan)}
    client = Mock()
    client.create_response.side_effect=respond
    def context(comp,trial):
        source = f'trial_{int(trial[6:])-1:03}'
        return {'competition':comp,'trial_id':trial,'status':'ready','source_trial_id':source,
                'plan_type':'continuation_delta_plan','metric':'rmse','objective':'minimize',
                'data_profile':{},'base_summary':{},'decision_context':{}}
    def execute(args,trial):
        folder = root/'experiments/isolated'/trial
        saved = json.loads((folder/'demo_experiment_plan.json').read_text())
        assert saved['status']=='ready'
        assert saved['execution_evidence_validation']['status']=='ready'
        result = run_trial(workspace,sys.executable,data_dir=workspace,metric='rmse',
                           write_submission_artifact=False,trial_directory=folder,
                           competition='isolated',trial_id=trial,timeout=30)
        assert result['status']=='completed',result
        shutil.copy2(result['metrics_path'],folder/'metrics.json')
        save_trial_code_snapshot(folder,workspace,['model.py'],allowed_paths=['model.py'])
        executed.append(trial)
        return {'status':'completed','trial_id':trial}
    def draft(comp,source,target,**kwargs):
        write(root,target,'continuation_context.json',{'source_trial_id':source})
        return {'status':'planned','next_experiment':{}}
    with patch.object(loop,'_paper_review_pending',return_value=False), \
         patch('research_agent.personal_experiment.settings_for_planner',return_value=None), \
         patch.object(loop,'revise_planned_trial_for_pending_insight',return_value=None), \
         patch.object(loop,'plan_next_workspace_trial',side_effect=draft), \
         patch.object(planner,'load_demo_context',side_effect=context), \
         patch.object(planner,'resolve_demo_model_policy',return_value={'experiment_planning':{'provider':'openai','model':'gpt-6.1-sol'}}), \
         patch.object(planner,'_build_planning_context_pack_if_needed',return_value={}), \
         patch.object(planner,'_write_continuation_context'), \
         patch.object(planner,'_write_proposed_plan_preview_safely'), \
         patch.object(planner,'_bind_plan_inputs',return_value=True), \
         patch.object(planner,'log_llm_decision',return_value={'decision':'call_llm'}), \
         patch.object(planner,'create_llm_client',return_value=client):
        callbacks = WorkspaceLoopCallbacks(prepare_trial=loop.prepare_trial_for_code,run_trial=execute,
            plan_successor=loop.plan_following_trial,sync_state=lambda comp:None,
            save_state=loop.save_loop_state,pause_requested=lambda:False)
        result = run_workspace_loop_graph({'competition':'isolated','selected_trials':['trial_002','trial_003'],
            'trial_index':0,'settings':vars(options())|{'code_writer':True},'rows':[],'steps':[],
            'last_completed_trial':'trial_001'},callbacks,thread_id='actual-entry-'+outcome)
    assert json.loads((root/'experiments/isolated/trial_002/internal/planned_code_base.json').read_text())==pinned
    assert list((root/'experiments/isolated/trial_002/internal/plan_revisions').glob('*/demo_experiment_plan.json'))
    assert 'planning_repair' in json.dumps(requests[0])
    if outcome=='completed':
        assert result['status']=='completed'
        assert executed==['trial_002','trial_003']
        assert result['next_trial']=='trial_004'
        assert client.create_response.call_count==3
        assert not (root/'experiments/isolated/trial_004/metrics.json').exists()
    elif outcome=='repair_blocked':
        assert result['status']=='failed' and result['phase']=='planning'
        assert executed==[] and result['next_trial']=='trial_002'
        assert client.create_response.call_count==1
        assert not (root/'experiments/isolated/trial_003').exists()
    else:
        assert result['status']=='failed' and result['phase']=='planning_next'
        assert executed==['trial_002'] and result['next_trial']=='trial_003'
        assert result['last_completed_trial']=='trial_002'
        assert client.create_response.call_count==3


def test_saved_revalidation_propagates_actual_block(isolated):
    plan={'status':'blocked','issues':['change_verification_missing_fields'],
          'execution_evidence_requirements':[{'kind':'attempt_history','axis':'preprocessing:offset','fields':[]}]}
    with patch.object(planner,'verification_issue',return_value=None), \
         patch.object(planner,'load_latest_decision_context',return_value={}), \
         patch.object(planner,'find_duplicate_candidate',return_value=None), \
         patch.object(planner,'_write_continuation_context') as continuation:
        result=planner.revalidate_saved_workspace_plan('isolated','trial_002',plan)
    assert result['status']=='blocked_planning'
    continuation.assert_not_called()
