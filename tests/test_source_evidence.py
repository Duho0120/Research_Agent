"""Legacy observations and read-only historical prerequisites use generic IDs."""
import json
from unittest.mock import Mock, patch

import pytest

from research_agent import code_writer_evidence as evidence
from research_agent import contract_coding


@pytest.fixture
def root(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    return tmp_path


def write(root,trial,name,value):
    path=root/'experiments/isolated'/trial/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')
    return path


def snapshot(root,trial,text):
    path=root/'experiments/isolated'/trial/'internal/code_snapshot/model.py'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8')
    return path


def test_legacy_work_id_recovers_observation_without_guessing_role(root):
    write(root,'trial_001','internal/execution_observation.json',{
        'status':'completed','attempt_id':'current','tasks':[{
            'task_id':'current:manual:transform:1','work_id':'coordinate_transform',
            'status':'completed','observed':{'blend_strength':.5}}]})
    record=evidence.collect_trial('isolated','trial_001')
    assert record['settings']['blend_strength']==.5
    assert record['settings']['coordinate_transform.blend_strength']==.5
    assert record['setting_sources']['blend_strength']['pointer']=='/tasks/0/observed'
    assert record['stage_settings'][0]['role']=='coordinate_transform'


def test_roleless_journal_recovers_only_current_attempt(root):
    write(root,'trial_001','internal/execution_observation.json',{'status':'completed','attempt_id':'current'})
    path=root/'experiments/isolated/trial_001/internal/execution/events.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(json.dumps({'attempt_id':attempt,'task_id':'manual:1',
        'work_id':'generic_operation','status':'completed','details':{'factor':value}})
        for attempt,value in [('old',9),('current',.25)]),encoding='utf-8')
    record=evidence.collect_trial('isolated','trial_001')
    assert record['settings']['generic_operation.factor']==.25
    assert record['setting_sources']['factor']['attempt_id']=='current'


def test_conflicting_legacy_values_stay_ambiguous(root):
    write(root,'trial_001','internal/execution_observation.json',{'status':'completed','tasks':[
        {'status':'completed','work_id':name,'observed':{'factor':value}}
        for name,value in [('first',.5),('second',.25)]]})
    record=evidence.collect_trial('isolated','trial_001')
    assert 'factor' not in record['settings']
    assert record['settings']['first.factor']==.5


def test_history_sources_are_separate_from_executed_values_and_do_not_restore_workspace(root):
    historical=snapshot(root,'trial_001','import math\nFACTOR=1.0\ndef transform(x):\n    return x * FACTOR\n')
    snapshot(root,'trial_002','def transform(x):\n    return x * 0.5\n')
    before=historical.read_bytes()
    plan={'source_trial_id':'trial_002','required_code_symbols':['transform'],
          'change_details':['Compare trial_001 and trial_002'],
          'source_code_requirements':[{'trial_id':'trial_001','symbols':['transform']}]}
    pack=evidence.build_evidence('isolated','trial_003',plan,code_base='trial_002')
    assert pack['status']=='ready'
    excerpts=pack['source_evidence']['excerpts']
    assert len(excerpts)==1 and excerpts[0]['trial_id']=='trial_001'
    assert 'FACTOR=1.0' in '\n'.join(chunk['source'] for chunk in excerpts[0]['chunks'])
    assert pack['references']['trial_001']['settings']=={}
    assert historical.read_bytes()==before
    assert not (root/'model.py').exists()
    assert pack['source_evidence']['catalog']['trial_002']['pinned_base_supplied_separately']


@pytest.mark.parametrize('source_request',[
    {'trial_id':'../other','symbols':['transform']},
    {'trial_id':'trial_004','symbols':['transform']},
    {'trial_id':'trial_001','symbols':[]},
    {'trial_id':'trial_001','symbols':['missing']},
    {'trial_id':'trial_001','symbols':['transform'],'path':'../private.py'}])
def test_invalid_or_missing_source_requirement_blocks_before_coding(root,source_request):
    snapshot(root,'trial_001','def transform(x): return x\n')
    pack=evidence.build_evidence('isolated','trial_003',{'source_code_requirements':[source_request]})
    assert pack['status']=='blocked'
    assert pack['error_kind']=='unsupported_prerequisites'


def test_other_experiment_cannot_supply_source(root):
    path=root/'experiments/other/trial_001/internal/code_snapshot/model.py'
    path.parent.mkdir(parents=True)
    path.write_text('def transform(x): return x\n')
    pack=evidence.build_evidence('isolated','trial_003',{
        'source_code_requirements':[{'trial_id':'trial_001','symbols':['transform']}]})
    assert pack['status']=='blocked'
    assert pack['source_evidence']['excerpts']==[]


def test_unsupported_verification_capability_blocks_in_planning(root):
    pack=evidence.build_evidence('isolated','trial_002',{
        'change_verification':{'required_capabilities':['interactive_shell']}})
    assert pack['status']=='blocked'


def test_required_history_without_snapshot_is_not_reported_available(root):
    pack=evidence.build_evidence('isolated','trial_002',{
        'change_verification':{'required_capabilities':['historical_source_inspection']}})
    assert pack['status']=='blocked'


def test_large_mandatory_source_is_blocked_without_partial_excerpts(root):
    snapshot(root,'trial_001','def transform(x):\n    """'+('a'*61000)+'"""\n    return x\n')
    pack=evidence.build_evidence('isolated','trial_002',{
        'source_code_requirements':[{'trial_id':'trial_001','symbols':['transform']}]})
    assert pack['status']=='blocked'
    assert pack['source_evidence']['excerpts']==[]


def test_actual_writer_request_contains_prior_source_and_legacy_observation(root):
    snapshot(root,'trial_001','def historical_transform(x): return x * 1.0\n')
    write(root,'trial_002','internal/execution_observation.json',{'status':'completed','attempt_id':'a',
        'tasks':[{'status':'completed','work_id':'transform','observed':{'factor':.5}}]})
    plan={'change_details':['Compare trial_001 and trial_002'], 'required_code_symbols':['historical_transform']}
    pack=evidence.build_evidence('isolated','trial_003',plan,code_base='trial_002')
    prompt=contract_coding._build_prompt('isolated',plan='Change factor to .25; compare before training',
        primary_axis='preprocessing:generic',writable=['model.py'],loader_sample=None,feedback=None,
        base_code={'model.py':'def current_transform(x): return x * .5\n'},execution_evidence=pack)
    client=Mock()
    client.create_response.return_value={'output_text':json.dumps({'status':'blocked','blocking_issues':['fixture stop after reading prompt']})}
    with patch.object(contract_coding,'log_decision'), \
         patch('research_agent.agents.code_writer_adapter._record_response_token_usage',return_value={}):
        contract_coding.run_contract_code_writer('isolated','trial_003',{
            'prompt':prompt,'execution_evidence':pack,'project_root':str(root),'allowed_paths':['model.py']},client=client)
    sent=client.create_response.call_args.args[0]['input'][1]['content']
    text=sent if isinstance(sent,str) else ''.join(block['text'] for block in sent)
    assert 'def historical_transform(x): return x * 1.0' in text
    assert 'def current_transform(x): return x * .5' in text
    assert '"factor": 0.5' in text
    assert 'saved_source_only_not_runtime_measurement' in text


def test_decorators_and_method_context_are_preserved(root):
    snapshot(root,'trial_001','class Adapter:\n    @staticmethod\n    def transform(x):\n        return x\n')
    pack=evidence.build_evidence('isolated','trial_003',{
        'source_code_requirements':[{'trial_id':'trial_001','symbols':['Adapter.transform']}]})
    chunk=pack['source_evidence']['excerpts'][0]['chunks'][0]
    assert chunk['start_line']==2 and '@staticmethod' in chunk['source']


def test_real_handoff_attaches_reference_without_restoring_it(root):
    prior=snapshot(root,'trial_001','def transform(x): return x * 1.0\n')
    baseline=snapshot(root,'trial_002','def transform(x): return x * .5\n')
    plan={'required_code_symbols':['transform'],'change_details':['Compare trial_001 to trial_002']}
    write(root,'trial_003','demo_experiment_plan.json',plan)
    workspace=root/'workspace'
    workspace.mkdir()
    with patch.object(contract_coding,'load_execution_profile',return_value={'project_root':str(workspace)}), \
         patch('research_agent.personal_experiment.settings_for_planner',return_value=None), \
         patch('research_agent.personal_input_contract.apply_input_requirements',return_value={'changed':False}):
        handoff=contract_coding.build_contract_handoff('isolated','trial_003',plan='Compare trial_001 and trial_002',
            primary_axis='preprocessing:generic',source_trial_id='trial_002')
    assert handoff['evidence_status']=='ready'
    assert (workspace/'model.py').read_text()==baseline.read_text()
    assert prior.read_text()=='def transform(x): return x * 1.0\n'
    assert 'def transform(x): return x * 1.0' in handoff['prompt']
    assert 'prospective same-data runtime comparison' in handoff['prompt']
