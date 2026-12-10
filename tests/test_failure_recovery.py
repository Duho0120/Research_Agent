import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from research_agent import failure_recovery as recovery, paths
from research_agent.contract_coding import _apply_response, validate_contract_code


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    monkeypatch.setattr('research_agent.agents.policy_gate.log_llm_decision',
                        lambda *a, **kw: {'decision': 'call_llm'})
    monkeypatch.setattr('research_agent.agents.code_writer_adapter._record_response_token_usage',
                        lambda *a, **kw: {})
    return tmp_path


class FakeClient:
    def __init__(self, action='repair_code', **kw):
        self.decision = dict(action=action, reason='verified local fault',
                             allowed_paths=['model.py'], **kw)
        self.calls = []

    def create_response(self, payload):
        self.calls.append(payload)
        return {'output_text': json.dumps(self.decision)}


def diagnose(root, result, client, stage='execution'):
    return recovery.diagnose_failure('example', 'trial_001', result, stage=stage,
            project_root=root, allow_api=True, model='gpt-6-luna', provider='openai', client=client)


def quota_failure():
    return {'status': 'code_writer_blocked', 'issues': ['api_error:OpenAI API error 429: '
            + json.dumps({'error': {'code': 'credit_balance_exhausted', 'type': 'insufficient_quota'}})]}


def test_quota_stops_without_call_or_repair_budget(sandbox):
    client = FakeClient()
    answer = diagnose(sandbox, {'execution': quota_failure()}, client)
    assert answer['reason'] == 'api_quota_exhausted'
    assert '충전' in answer['user_action']
    assert not client.calls
    assert not recovery._journal_path('example', 'trial_001').exists()


def test_rate_limit_is_not_misclassified_as_quota(sandbox):
    client = FakeClient('request_researcher')
    failure = {'error': 'OpenAI API error 429: ' + json.dumps({'error': {'code': 'rate_limit_exceeded'}})}
    assert recovery.api_service_blocker(failure) is None
    diagnose(sandbox, failure, client)
    assert len(client.calls) == 1


def test_quota_during_diagnosis_preserves_cause_and_allows_later_repair(sandbox):
    class Unavailable:
        def create_response(self, payload):
            raise RuntimeError(quota_failure()['issues'][0])
    answer = diagnose(sandbox, {'error': 'ordinary code failure'}, Unavailable())
    assert answer['reason'] == 'api_quota_exhausted'
    assert 'credit_balance_exhausted' in answer['error']
    client = FakeClient('retry_stage')
    assert diagnose(sandbox, {'error': 'ordinary code failure'}, client)['action'] == 'retry_stage'
    assert len(client.calls) == 1


def test_old_quota_only_attempts_do_not_exhaust_code_repairs(sandbox):
    client = FakeClient('retry_stage')
    first = diagnose(sandbox, {'error': 'ordinary code failure'}, client)
    path = Path(first['journal'])
    journal = json.loads(path.read_text())
    old = journal['attempts'][0]
    old['status'] = 'diagnosis_failed'
    old['decision'] = {'reason': 'recovery_diagnosis_failed:RuntimeError'}
    second = dict(old, number=2)
    journal['attempts'].append(second)
    path.write_text(json.dumps(journal))
    for number in (1, 2):
        (path.parent / f'{number:03d}-evidence.json').write_text(json.dumps({'context': quota_failure()}))
    answer = diagnose(sandbox, {'error': 'ordinary code failure'}, client)
    assert answer['action'] == 'retry_stage'
    assert len(json.loads(path.read_text())['attempts']) == 3


def test_quota_is_explained_in_existing_failed_trial_panel(sandbox, monkeypatch):
    from research_agent import web_app
    monkeypatch.setattr(web_app, 'saved_execution_failure', lambda *a: quota_failure())
    html = web_app.execution_repair_panel('example', {'status': 'failed', 'failed_trial_id': 'trial_001'})
    assert 'API 잔액' in html and '충전' in html
    assert '코드를 수정합니다' not in html


def test_unknown_failure_uses_sources_and_actual_log(sandbox):
    (sandbox/'model.py').write_text('import helpers\n', encoding='utf-8')
    (sandbox/'helpers.py').write_text('def f(): return 1\n', encoding='utf-8')
    (sandbox/'run.log').write_text('unknown numerical fault', encoding='utf-8')
    client = FakeClient()
    answer = diagnose(sandbox, {'status': 'never_seen_this_error',
             'workspace_run': {'command_results': [{'log_path': str(sandbox/'run.log')}] }}, client)
    assert answer['action'] == 'repair_code'
    prompt = client.calls[0]['input'][1]['content']
    assert 'unknown numerical fault' in prompt and 'def f()' in prompt
    assert 'medium' == client.calls[0]['reasoning']['effort']
    assert Path(answer['journal']).exists()


def test_repeat_after_restart_does_not_call_llm(sandbox):
    (sandbox/'model.py').write_text('x=1')
    client = FakeClient()
    failure = {'status': 'unknown', 'error': 'bad', 'updated_at': 'old'}
    first = diagnose(sandbox, failure, client)
    recovery.record_outcome('example', 'trial_001', first, failure)
    answer = diagnose(sandbox, dict(failure, updated_at='new'), client)
    assert answer['reason'] == 'same_failure_without_new_evidence'
    assert len(client.calls) == 1


def test_new_source_is_new_evidence_but_action_budget_is_durable(sandbox):
    client = FakeClient()
    for i in range(3):
        (sandbox/'model.py').write_text('x='+str(i))
        answer = diagnose(sandbox, {'status': 'new_error'}, client)
    assert answer['reason'] == 'recovery_limit_reached'
    assert len(client.calls) == 2


def test_only_imported_modules_are_exposed(sandbox):
    (sandbox/'model.py').write_text('from util.calc import compute\n')
    (sandbox/'util').mkdir()
    (sandbox/'util/calc.py').write_text('from .extra import value\n')
    (sandbox/'util/extra.py').write_text('value=3\n')
    (sandbox/'private.py').write_text('secret=123\n')
    assert set(recovery.related_sources(sandbox)) == {'model.py','util/calc.py','util/extra.py'}


@pytest.mark.parametrize('name', ['../escape.py','C:/escape.py','/escape.py','data/labels.py',
    'outputs/metrics.py','research_agent/app.py','.env.py','safe.py:stream'])
def test_repair_paths_are_confined(sandbox, name):
    assert recovery.safe_code_path(sandbox, name) is None
    handoff={'project_root': str(sandbox), 'allowed_paths': [name]}
    assert _apply_response(handoff, {'files': [{'path':name,'content':'x=1'}]})['issues']


def test_invalid_scope_and_corrupt_journal_stop(sandbox):
    (sandbox/'model.py').write_text('x=1')
    client = FakeClient()
    client.decision['allowed_paths'] = ['data/labels.py']
    assert diagnose(sandbox, {'status':'new'}, client)['reason'].startswith('recovery_diagnosis_failed')
    p = sandbox/'experiments/example/trial_001/internal/recovery/journal.json'
    p.write_text('broken')
    assert diagnose(sandbox, {'status':'other'}, client)['reason'] == 'recovery_journal_unreadable'


def test_nested_module_patch_preserves_relative_path_and_cpu_runs(sandbox):
    (sandbox/'util').mkdir()
    (sandbox/'util/value.py').write_text('def value(): return 1/0\n')
    (sandbox/'model.py').write_text('from util.value import value\ndef fit(x,y): return value()\ndef predict(m,x): return [m]*len(x)\n')
    handoff={'project_root':str(sandbox),'allowed_paths':['util/value.py'],
             'base_code_restored':['util/value.py'],'runtime_repair':True}
    changed=_apply_response(handoff, {'patch_updates':[{'path':'util/value.py',
                 'find':'1/0','replace':'2'}]})
    assert changed == {'changed_files':['util/value.py'],'issues':[]}
    assert validate_contract_code(sandbox, handoff, changed['changed_files']) == []
    result=subprocess.run([sys.executable,'-c','import model; assert model.predict(model.fit([],[]),[1,2]) == [2,2]'],
                          cwd=sandbox,capture_output=True,text=True,timeout=20)
    assert result.returncode == 0, result.stderr


def test_multi_file_patch_is_atomic_on_syntax_failure(sandbox):
    (sandbox/'model.py').write_text('x=1\n')
    handoff={'project_root':str(sandbox),'allowed_paths':['model.py','helper.py']}
    result=_apply_response(handoff, {'patch_updates':[{'path':'model.py','find':'1','replace':'2'}],
                                     'files':[{'path':'helper.py','content':'def broken('}]})
    assert result['issues'] and (sandbox/'model.py').read_text() == 'x=1\n'
    assert not (sandbox/'helper.py').exists()


def test_unexpected_exception_retries_stage_and_records_outcome(sandbox, monkeypatch):
    client=FakeClient(action='retry_stage')
    monkeypatch.setattr('research_agent.agents.code_writer_adapter.create_llm_client', lambda provider: client)
    calls=[]
    def execute():
        calls.append(1)
        if len(calls)==1: raise OSError('temporary write failure')
        return {'status':'completed'}
    result=recovery.invoke_stage(execute,competition='example',trial_id='trial_001',stage='results',
                success={'completed'},model='gpt-6-luna',provider='openai',allow_api=True)
    assert result['status']=='completed' and len(calls)==2
    journal=json.loads((sandbox/'experiments/example/trial_001/internal/recovery/journal.json').read_text())
    assert journal['attempts'][0]['outcome']['status']=='completed'


def test_intentional_wait_and_no_permission_never_call(sandbox, monkeypatch):
    client=FakeClient()
    monkeypatch.setattr('research_agent.agents.code_writer_adapter.create_llm_client',lambda provider: client)
    args=dict(competition='example',trial_id='trial_001',stage='planning',success={'planned'},
              model='gpt-6-luna',provider='openai')
    assert recovery.invoke_stage(lambda:{'status':'awaiting_paper_review'},allow_api=True,**args)['status']=='awaiting_paper_review'
    assert recovery.invoke_stage(lambda:{'status':'weird_failure'},allow_api=False,**args)['recovery']['reason']=='api_call_not_enabled'
    assert not client.calls


def test_saved_contract_error_is_not_lost(sandbox):
    from research_agent.runtime_repair import saved_repair_blockers, saved_execution_failure
    directory=sandbox/'experiments/example/trial_001/internal'
    directory.mkdir(parents=True)
    (directory.parent/'auto_loop_trial.json').write_text(json.dumps({'status':'code_writer_rejected'}))
    (directory/'contract_coding_result.json').write_text(json.dumps({'issues':['helper_symbol_missing']}))
    assert saved_repair_blockers('example','trial_001')==['helper_symbol_missing']
    assert saved_execution_failure('example','trial_001')['issues']==['helper_symbol_missing']


def test_results_resume_does_not_repeat_successful_training(sandbox):
    from scripts import generic_workspace_auto_loop as loop
    with patch.object(loop,'load_json',side_effect=[{'status':'accepted'},{'status':'completed'},{'status':'blocked'}]), \
         patch.object(loop,'collect_workspace_metrics',return_value={'status':'collected'}) as collect, \
         patch.object(loop,'run_workspace_pipeline') as train:
        result=loop._recover_completed_execution('example','trial_001')
    assert result['metrics_collection']['status']=='collected'
    collect.assert_called_once();train.assert_not_called()


def test_preflight_imports_without_training_or_data_access(sandbox):
    (sandbox/'model.py').write_text('def fit(*a): raise AssertionError("must not train")\ndef predict(*a): return []\n')
    (sandbox/'data_loader.py').write_text('def load_samples(*a): raise AssertionError("must not read data")\n')
    answer=recovery.preflight_code('example','trial_001',{'project_root':str(sandbox),'python':sys.executable})
    assert answer['status']=='ready'
    (sandbox/'model.py').write_text('import nonexistent_recovery_dependency\n')
    answer=recovery.preflight_code('example','trial_001',{'project_root':str(sandbox),'python':sys.executable})
    assert answer['status']=='failed' and 'ModuleNotFoundError' in answer['error']


def test_selected_base_restores_repaired_dependencies_without_unlocking(sandbox):
    from research_agent.code_snapshot import save_trial_code_snapshot
    from research_agent.contract_coding import _restore_base_code
    root=sandbox/'workspace';root.mkdir();(root/'util').mkdir()
    (root/'model.py').write_text('from util.calc import value\n')
    (root/'util/calc.py').write_text('value=7\n')
    save_trial_code_snapshot(sandbox/'experiments/example/trial_001',root,
                            ['model.py','util/calc.py'],allowed_paths=['model.py','util/calc.py'])
    (root/'util/calc.py').write_text('value=99\n')
    code,issues=_restore_base_code('example','trial_001',root,['model.py'])
    assert (root/'util/calc.py').read_text()=='value=7\n'
    assert list(code)==['model.py'] and not issues


def test_repair_handoff_preserves_failed_code_and_uses_selected_scope(sandbox):
    from research_agent.contract_coding import build_contract_handoff
    (sandbox/'model.py').write_text('def fit(x,y): return 3\ndef predict(m,x): return [m]*len(x)\n')
    (sandbox/'data_loader.py').write_text('def load_samples(*a): return []\n')
    before=(sandbox/'model.py').read_text()
    decision={'action':'repair_code','allowed_paths':['data_loader.py'],
              'repair_instructions':'repair label extraction preserving split'}
    with patch('research_agent.contract_coding.load_execution_profile',return_value={'project_root':str(sandbox)}), \
         patch('research_agent.code_writer_evidence.build_evidence',return_value={'status':'ready','references':{}}), \
         patch('research_agent.personal_input_contract.apply_input_requirements',return_value={}), \
         patch('research_agent.personal_experiment.settings_for_planner',return_value=None), \
         patch('research_agent.insight_queue.environment_plan_issues',return_value=[]), \
         patch('research_agent.user_insight_policy._insight_for_target_trial',return_value=None), \
         patch('research_agent.contract_coding._restore_base_code') as restore:
        handoff=build_contract_handoff('example','trial_002',plan='use existing goal',source_trial_id='trial_001',
                          feedback={'runtime_repair':True,'recovery':decision})
    restore.assert_not_called()
    assert handoff['allowed_paths']==['data_loader.py']
    assert 'repair label extraction' in handoff['prompt']
    assert (sandbox/'model.py').read_text()==before


def test_corrupt_journal_schema_and_storage_exception_preserve_original_failure(sandbox,monkeypatch):
    path=sandbox/'experiments/example/trial_001/internal/recovery/journal.json'
    path.parent.mkdir(parents=True);path.write_text('[]')
    assert diagnose(sandbox,{'status':'new'},FakeClient())['reason']=='recovery_journal_unreadable'
    monkeypatch.setattr(recovery,'diagnose_failure',lambda *a,**kw: (_ for _ in ()).throw(PermissionError('locked')))
    answer=recovery.invoke_stage(lambda:{'status':'original_error','error':'original detail'},
        competition='example',trial_id='trial_002',stage='execution',success={'completed'},
        model='gpt-6-luna',provider='openai',allow_api=True)
    assert answer['status']=='original_error' and answer['error']=='original detail'
    assert answer['recovery']['reason']=='recovery_infrastructure_failed'


def test_unknown_cpu_execution_failure_is_repaired_with_fixed_runner_split(sandbox):
    from execution_core import run_trial
    root=sandbox/'workspace';root.mkdir();(root/'data').mkdir()
    (root/'data_loader.py').write_text(
        'def load_samples(data_dir,split): return [{"id":str(i),"x":float(i),"y":2.0*i} for i in range(20)]\n'
        'def label_keys(): return ["y"]\n')
    (root/'model.py').write_text('from helper import scale\ndef fit(samples): return scale()\ndef predict(fitted,sample): return {"y":sample["x"]*fitted}\n')
    (root/'helper.py').write_text('def scale(): return 1/0\n')
    folder=sandbox/'experiments/example/trial_001'
    before=run_trial(root,sys.executable,data_dir=root/'data',metric='rmse',
        write_submission_artifact=False,seed=42,trial_directory=folder,competition='example',trial_id='trial_001',timeout=30)
    assert before['status']!='completed'
    original_assignments=(root/'outputs/sample_assignments.csv').read_bytes()
    client=FakeClient();client.decision['allowed_paths']=['helper.py']
    decision=diagnose(root, {'status':'unexpected_numeric_failure','workspace_run':before},client)
    assert decision['action']=='repair_code'
    changed=_apply_response({'project_root':str(root),'allowed_paths':decision['allowed_paths'],
              'base_code_restored':['helper.py'],'runtime_repair':True},
              {'patch_updates':[{'path':'helper.py','find':'1/0','replace':'2.0'}]})
    assert not changed['issues']
    assert recovery.preflight_code('example','trial_001',{'project_root':str(root),'python':sys.executable})['status']=='ready'
    after=run_trial(root,sys.executable,data_dir=root/'data',metric='rmse',
        write_submission_artifact=False,seed=42,trial_directory=folder,competition='example',trial_id='trial_001',timeout=30)
    assert after['status']=='completed',after
    assert after['cv_score']==0.0
    assert (root/'outputs/sample_assignments.csv').read_bytes()==original_assignments
    recovery.record_outcome('example','trial_001',decision,{'status':'completed'})
    assert not (root/'outputs/submission.csv').exists()
