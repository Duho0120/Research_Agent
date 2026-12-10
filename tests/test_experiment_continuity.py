"""Cross-boundary regressions for saved plans, observed settings and retries."""
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from research_agent import code_writer_evidence as evidence
from research_agent import demo_one_cycle as planning
from research_agent.graph.workspace_loop_graph import WorkspaceLoopCallbacks, run_workspace_loop_graph
from research_agent.runtime_repair import saved_execution_failure
from research_agent.state_db_sync import _trial_status


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    return tmp_path


def write(root, trial, name, value):
    path = root / 'experiments/isolated' / trial / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def requirement(field='blend_strength'):
    return {'execution_evidence_requirements': [
        {'kind':'attempt_history', 'axis':'preprocessing:filter', 'fields':[field]}]}


def observed(root, *, attempt='current', status='completed', tasks=None):
    write(root, 'trial_001', 'demo_experiment_plan.json', {
        'primary_change_axis':'preprocessing:filter', 'candidate':{'name':'filter_0.5'}})
    return write(root, 'trial_001', 'internal/execution_observation.json', {
        'status':status, 'attempt_id':attempt, 'tasks':tasks or [
            {'task_id':'p', 'status':'completed', 'observed':{'role':'preprocessing', 'blend_strength':.5}},
            {'task_id':'t', 'status':status, 'observed':{'role':'training', 'epoch':2, 'learning_rate':.02}}]})


def test_invalid_evidence_rejected_before_plan_ready(root):
    invalid = {'execution_evidence_requirements': [
        {'kind':'attempt_history', 'axis':'preprocessing:filter', 'fields':[]}]}
    plan = planning._normalize_plan(invalid, {'competition':'isolated'})
    assert 'Evidence fields must be explicit setting names' in plan['issues']
    with patch.object(planning, 'log_decision'):
        plan = planning._write_plan_result('isolated', 'trial_002', {**plan,'status':'ready','next_action':'code'})
    assert plan['status'] == 'blocked'
    assert plan['execution_evidence_validation']['error_kind'] == 'invalid_requirements'


@pytest.mark.parametrize('field', ['blend_strength','preprocessing.blend_strength'])
def test_preprocessing_parameters_satisfy_actual_evidence(root, field):
    observed(root)
    pack = evidence.build_evidence('isolated', 'trial_002', requirement(field))
    assert pack['status'] == 'ready'
    assert pack['requirements'][0]['attempts'][0]['values'][field] == .5
    source = evidence.collect_trial('isolated','trial_001')['setting_sources'][field]
    assert source['attempt_id'] == 'current'


def test_nested_settings_have_explicit_paths(root):
    observed(root, tasks=[{'status':'completed', 'observed':{
        'role':'preprocessing', 'filter':{'strength':.25}}}])
    pack = evidence.build_evidence('isolated', 'trial_002', requirement('preprocessing.filter.strength'))
    assert pack['status'] == 'ready'


def test_ambiguous_observations_are_not_silently_chosen(root):
    observed(root, tasks=[{'status':'completed', 'observed':{'role':role,'size':size}}
                          for role,size in [('preprocessing',10),('validation',20)]])
    assert evidence.build_evidence('isolated','trial_002',requirement('size'))['status'] == 'blocked'
    assert evidence.build_evidence('isolated','trial_002',requirement('validation.size'))['status'] == 'ready'


def test_journal_preprocessing_and_restarted_task_do_not_leak(root):
    observed(root)
    events = root / 'experiments/isolated/trial_001/internal/execution/events.jsonl'
    events.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {'attempt_id':'old', 'task_id':'p', 'status':'completed', 'details':{'role':'preprocessing','blend_strength':9}},
        {'attempt_id':'current', 'task_id':'p', 'status':'completed', 'details':{'role':'preprocessing','blend_strength':.5,'old_option':1}},
        {'attempt_id':'current', 'task_id':'p', 'status':'started', 'details':{'role':'preprocessing'}},
        {'attempt_id':'current', 'task_id':'p', 'status':'completed', 'details':{'role':'preprocessing','blend_strength':.25}}]
    events.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
    record = evidence.collect_trial('isolated', 'trial_001')
    assert record['settings']['blend_strength'] == .25
    assert 'old_option' not in record['settings']
    assert record['setting_sources']['blend_strength']['line'] == 4


def test_candidate_history_is_separate_from_numerical_dependencies(root):
    observed(root)
    pack = evidence.build_evidence('isolated','trial_002', {'execution_evidence_requirements':[
        {'kind':'candidate_history','axis':'preprocessing:filter'}]})
    assert pack['status'] == 'ready'
    item = pack['requirements'][0]['attempts'][0]
    assert item['declared_candidate']['name'] == 'filter_0.5'
    assert item['candidate_authority'] == 'saved_plan_not_execution_verification'
    assert evidence.build_evidence('isolated','trial_002', requirement('unobserved'))['status'] == 'blocked'


@pytest.mark.parametrize('metrics_attempt', ['old', None])
def test_failed_retry_does_not_own_previous_score(root, metrics_attempt):
    observed(root, attempt='new', status='failed')
    write(root,'trial_001','metrics.json', {'attempt_id':metrics_attempt,'cv_score':.9,'metric':'macro_f1'})
    record = evidence.collect_trial('isolated','trial_001')
    assert record['score'] == {}
    assert record['last_valid_result']['score']['cv_score'] == .9
    assert record['settings']['learning_rate'] == .02


def test_valid_attempt_owns_score(root):
    observed(root)
    write(root,'trial_001','metrics.json', {'attempt_id':'current','cv_score':.9})
    record = evidence.collect_trial('isolated','trial_001')
    assert record['score']['attempt_id'] == 'current'
    assert record['score_binding'] == 'attempt_id'


def test_completed_attempt_does_not_claim_unbound_legacy_score(root):
    observed(root)
    write(root,'trial_001','metrics.json', {'cv_score':.9})
    record = evidence.collect_trial('isolated','trial_001')
    assert record['score'] == {}
    assert record['last_valid_result']['score']['cv_score'] == .9


def test_saved_evidence_failure_is_identified_as_plan_not_model_failure(root):
    write(root,'trial_002','auto_loop_trial.json', {'status':'execution_evidence_blocked'})
    write(root,'trial_002','internal/code_writer_evidence.json', {
        'error_kind':'invalid_requirements','issues':['empty fields'],'next_action':'revise-demo-plan'})
    result = saved_execution_failure('isolated','trial_002')
    assert result['blocked_stage'] == 'execution_evidence'
    assert result['next_action'] == 'revise-demo-plan'


@pytest.mark.parametrize('repair_valid', [True, False])
def test_saved_plan_repair_is_bounded_and_preserves_pinned_base(root, repair_valid):
    folder = write(root,'trial_002','demo_experiment_plan.json', {
        'status':'ready','source_trial_id':'trial_001','primary_change_axis':'preprocessing:filter',
        'execution_evidence_requirements':[{'kind':'attempt_history','axis':'preprocessing:filter','fields':[]}]
    }).parent
    pinned = {'code_base_trial_id':'trial_001','code_base_hashes':{'model.py':'pinned'}}
    write(root,'trial_002','internal/planned_code_base.json', pinned)
    def generate(comp, trial, context, **kwargs):
        assert context['code_base_trial_id'] == 'trial_001'
        assert context['code_base_hashes'] == pinned['code_base_hashes']
        assert context['planning_repair']['validation']['error_kind'] == 'invalid_requirements'
        plan = {**pinned, 'status':'ready' if repair_valid else 'blocked',
                'issues':[] if repair_valid else ['still invalid'],
                'source_trial_id':'trial_001', 'primary_change_axis':'preprocessing:filter',
                'execution_evidence_validation':{'status':'ready' if repair_valid else 'blocked'}}
        return plan
    with patch.object(planning,'load_demo_context',return_value={'status':'ready','competition':'isolated','trial_id':'trial_002','source_trial_id':'trial_001'}), \
         patch('research_agent.personal_experiment.settings_for_planner',return_value=None), \
         patch.object(planning,'resolve_demo_model_policy',return_value={'experiment_planning':{}}), \
         patch.object(planning,'_build_planning_context_pack_if_needed',return_value={}), \
         patch.object(planning,'_write_continuation_context'), \
         patch.object(planning,'_write_proposed_plan_preview_safely'), \
         patch.object(planning,'_bind_plan_inputs',return_value=True), \
         patch.object(planning,'create_demo_experiment_plan',side_effect=generate) as create:
        result = planning.prepare_workspace_trial_plan('isolated','trial_002',allow_api=True)
    assert result['status'] == ('planned' if repair_valid else 'blocked_planning')
    assert create.call_count == 1
    assert list((folder/'internal/plan_revisions').glob('*/demo_experiment_plan.json'))
    assert json.loads((folder/'internal/planned_code_base.json').read_text()) == pinned
    assert not (folder.parent/'trial_003').exists()


def test_failure_is_saved_before_sync_and_preserves_completed_trial(root):
    saved = {}
    def save(**updates):
        saved.update(updates)
        return dict(saved)
    def sync(comp):
        assert saved['status'] == 'failed'
        assert saved['failed_trial_id'] == 'trial_002'
        assert saved['failure_details']['issues'] == ['missing parameter']
    callbacks = WorkspaceLoopCallbacks(
        prepare_trial=lambda *a:{'status':'planned'},
        run_trial=lambda *a:{'status':'execution_evidence_blocked','issues':['missing parameter']},
        plan_successor=Mock(side_effect=AssertionError('must not advance')),
        sync_state=sync,save_state=save,pause_requested=lambda:False)
    result = run_workspace_loop_graph({
        'competition':'isolated','selected_trials':['trial_002'],'trial_index':0,
        'last_completed_trial':'trial_001','settings':{'code_writer':True},'rows':[],'steps':[]},
        callbacks,thread_id='continuity-failed')
    assert result['status'] == 'failed'
    assert result['next_trial'] == 'trial_002'
    assert result['last_completed_trial'] == 'trial_001'
    callbacks.plan_successor.assert_not_called()


def test_latest_trial_failure_overrides_old_cycles_in_database_status(root):
    assert _trial_status(plan={'status':'ready'},result_cycle={'status':'completed'},
        demo_cycle={},graph_cycle={},workspace_run={},metrics={'cv_score':.9},
        auto_loop={'status':'execution_evidence_blocked'}) == 'execution_evidence_blocked'


def test_no_api_saved_invalid_plan_blocks_before_binding(root):
    write(root,'trial_002','demo_experiment_plan.json', {
        'status':'ready','execution_evidence_requirements':[{
            'kind':'attempt_history','axis':'preprocessing:filter','fields':[]}]})
    with patch('research_agent.personal_experiment.settings_for_planner',return_value=None), \
         patch.object(planning,'create_demo_experiment_plan') as create, \
         patch.object(planning,'_bind_plan_inputs') as bind:
        result = planning.prepare_workspace_trial_plan('isolated','trial_002',allow_api=False)
    assert result['status'] == 'blocked_planning'
    assert result['next_action'] == 'revise-demo-plan'
    create.assert_not_called()
    bind.assert_not_called()


def test_repair_panel_explains_same_trial_plan_repair(root):
    from research_agent.web_app import execution_repair_panel
    write(root,'trial_002','auto_loop_trial.json', {'status':'execution_evidence_blocked','issues':['empty fields']})
    html = execution_repair_panel('isolated',{
        'status':'failed','failed_trial_id':'trial_002','next_trial':'trial_003'})
    assert 'trial_002' in html
    assert '같은 회차' in html
    assert '계획을 한 번 다시 작성' in html
    assert '이 회차의 코드를 수정' not in html


def test_database_sync_uses_failed_trial_identity_and_keeps_score(root):
    from research_agent.state_db_sync import _sync_trial
    from research_agent.state_db import get_trial_summary
    folder = write(root,'trial_002','demo_experiment_plan.json', {'status':'ready'}).parent
    write(root,'trial_002','metrics.json', {'cv_score':.8,'metric':'macro_f1','objective':'maximize'})
    loop = root/'demo_workspaces/_runtime/auto_loop_state.json'
    loop.parent.mkdir(parents=True)
    loop.write_text(json.dumps({'competition':'isolated','status':'failed',
        'failed_trial_id':'trial_002','next_trial':'trial_003','error':'execution_evidence_blocked'}))
    db = root/'memory/research_agent.sqlite3'
    _sync_trial('isolated','trial_002',folder,db,{'platform':'local_research'})
    summary = get_trial_summary('isolated','trial_002',db)
    assert summary['status'] == 'execution_evidence_blocked'
    assert summary['local_score'] == .8


@pytest.mark.parametrize('classification', [False, True])
def test_real_local_rounds_and_failed_retry_keep_own_results(root, classification):
    from execution_core import run_trial
    workspace = root/'workspace'
    workspace.mkdir()
    target = 'i % 2' if classification else 'float(i) * 2'
    (workspace/'data_loader.py').write_text(
        'def load_samples(data_dir, split):\n'
        '    assert split == "train", "personal experiments have no test/submission split"\n'
        f'    return [{{"id":i,"x":float(i),"y":{target}}} for i in range(20)]\n'
        'def label_keys(): return ["y"]\n',encoding='utf-8')
    def execute(trial, broken=False):
        prediction = 'int(sample["x"]) % 2' if classification else 'sample["x"] * 2'
        model = ('def fit(samples):\n    raise RuntimeError("isolated retry fixture")\n' if broken else
                 'def fit(samples): return None\n')
        model += f'def predict(fitted, sample): return {{"y":{prediction}}}\n'
        (workspace/'model.py').write_text(model,encoding='utf-8')
        folder = root/'experiments/isolated'/trial
        result = run_trial(workspace,sys.executable,data_dir=workspace,
            metric='macro_f1' if classification else 'rmse',write_submission_artifact=False,
            holdout_ratio=.5,
            trial_directory=folder,competition='isolated',trial_id=trial,timeout=30)
        if result['status']=='completed':
            shutil.copy2(result['metrics_path'],folder/'metrics.json')
        return result
    first = execute('trial_001')
    second = execute('trial_002')
    assert first['status'] == 'completed', first
    assert second['status'] == 'completed', second
    old_metrics = (root/'experiments/isolated/trial_002/metrics.json').read_bytes()
    failed = execute('trial_002',broken=True)
    assert failed['status'] != 'completed'
    assert (root/'experiments/isolated/trial_002/metrics.json').read_bytes() == old_metrics
    record = evidence.collect_trial('isolated','trial_002')
    assert record['score'] == {}
    assert record['last_valid_result']['score']['attempt_id'] == second['attempt_id']
    repaired = execute('trial_002')
    third = execute('trial_003')
    assert all(r['status']=='completed' for r in (first,second,repaired,third))
    assert len({r['attempt_id'] for r in (first,second,failed,repaired,third)}) == 5
    assert evidence.collect_trial('isolated','trial_002')['score']['attempt_id'] == repaired['attempt_id']
    assert not (workspace/'outputs/submission.csv').exists()
    assert not (root/'experiments/isolated/trial_004').exists()
