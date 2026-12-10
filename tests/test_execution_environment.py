import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
from research_agent.execution_environment import (
    PREPARATION_REQUIRED, PROBE_PREFIX, probe_runtime,check_execution_environment,
    guard_execution_environment,is_environment_failure,classify_execution_environment_failure,
)
from research_agent.environment_settings import check_or_bind_runtime,render_environment_settings
from research_agent.interface_contract import submit_human_insight


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


@pytest.fixture
def environment(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    root=tmp_path/'workspace';root.mkdir()
    (root/'model.py').write_text('import torch\n# preserved model\n',encoding='utf-8')
    profile={'python':sys.executable,'project_root':str(root),'platform':'local_research','execution_model':'contract'}
    write(tmp_path/'competitions/example/execution_profile.yaml',profile)
    folder=tmp_path/'experiments/example/trial_002';folder.mkdir(parents=True)
    write(folder/'demo_experiment_plan.json',{'status':'ready','primary_change_axis':'execution_environment:xpu'})
    write(folder/'internal/personal_runtime_context.json',{'trial_id':'trial_002','profile':profile,'manifest':{'files':[]},'comparison_id':'fixed-data'})
    submit_human_insight('example','trial_001',insight='Intel Arc GPU로 학습해주세요. 그리고 학습률을 0.001로 조정해주세요')
    return tmp_path,profile,folder


def unavailable():
    return {'status':'preparation_required','reason':'pytorch_without_xpu','torch_version':'2.9.1+cpu','selected_device':None}


def ready():
    return {'status':'ready','reason':'device_initialization_passed','torch_version':'fixture+xpu','selected_device':'xpu','jetson':False}


def test_probe_uses_configured_python_and_handles_nonzero_timeout_and_bad_result(tmp_path,monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    request={'target':'xpu'}
    with patch('research_agent.execution_environment.subprocess.run',return_value=subprocess.CompletedProcess([],0,'noise\n'+PROBE_PREFIX+json.dumps(ready()),'')) as run:
        assert probe_runtime('chosen-python',request)['status']=='ready'
        assert run.call_args.args[0][0]=='chosen-python'
        assert run.call_args.kwargs['timeout']==30 and 'shell' not in run.call_args.kwargs
    with patch('research_agent.execution_environment.subprocess.run',side_effect=subprocess.TimeoutExpired('probe',30)):
        assert probe_runtime('chosen-python',request)['reason']=='runtime_probe_timeout'
    with patch('research_agent.execution_environment.subprocess.run',return_value=subprocess.CompletedProcess([],1,PROBE_PREFIX+json.dumps(ready()),'broken runtime')):
        assert probe_runtime('chosen-python',request)['status']=='preparation_required'
    with patch('research_agent.execution_environment.subprocess.run',return_value=subprocess.CompletedProcess([],0,PROBE_PREFIX+json.dumps({**ready(),'selected_device':'cpu'}),'')):
        assert probe_runtime('chosen-python',request)['status']=='preparation_required'


def test_unavailable_environment_blocks_before_loader_writer_or_workspace_changes(environment):
    from scripts import generic_workspace_auto_loop as loop
    root,profile,folder=environment
    model=Path(profile['project_root'])/'model.py';before=model.read_bytes()
    with patch('research_agent.execution_environment.probe_runtime',return_value=unavailable()),patch.object(loop,'save_loop_state'),patch.object(loop,'generate_data_loader') as loader,patch.object(loop,'run_contract_code_writer') as writer:
        result=loop.run_contract_code_writer_trial('example','trial_002',model='test',provider='openai',allow_api=True,trial_llm_calls=None,strategy_calls_today=None)
    assert result['status']==PREPARATION_REQUIRED
    loader.assert_not_called();writer.assert_not_called()
    assert model.read_bytes()==before
    report=json.loads((folder/'internal/execution_environment_check.json').read_text(encoding='utf-8'))
    assert report['torch_version']=='2.9.1+cpu' and not report['installation_performed']
    from research_agent.insight_queue import queued_requests
    assert queued_requests('example')[0]['target_trial'] is None


def test_direct_execution_bridge_blocks_before_metric_or_model_execution(environment):
    from research_agent import contract_execution
    with patch.object(contract_execution,'validate_execution_profile',return_value={'status':'ready','issues':[]}),patch('research_agent.execution_environment.probe_runtime',return_value=unavailable()),patch.object(contract_execution,'provision_metric') as metric,patch.object(contract_execution,'run_trial') as run:
        result=contract_execution.run_contract_pipeline('example','trial_002',run_now=True)
    assert result['status']==PREPARATION_REQUIRED
    metric.assert_not_called();run.assert_not_called()


def test_runtime_device_failure_is_not_sent_to_code_repair(environment):
    from scripts.generic_workspace_auto_loop import _should_retry_after_coding_failure
    failure={'status':'workspace_run_failed','workspace_run':{'status':'failed','failure':{'error':'RuntimeError: Requested XPU training is unavailable in this PyTorch runtime.'}}}
    assert is_environment_failure(failure)
    assert not _should_retry_after_coding_failure(failure)
    result=classify_execution_environment_failure('example','trial_002',failure)
    assert result['status']==PREPARATION_REQUIRED and result['failed_stage']=='execution_environment'
    assert not is_environment_failure({'failure':{'error':'ValueError: incorrect model shape'}})


def test_saved_device_error_does_not_poison_a_prepared_runtime(environment):
    from research_agent.runtime_repair import saved_execution_failure
    root,profile,folder=environment
    write(folder/'workspace_run.json',{'status':'failed','failure':{'error':'Requested XPU training is unavailable'}})
    assert saved_execution_failure('example','trial_002')=={}


def test_unavailable_candidate_cannot_rebind_frozen_context(environment):
    root,profile,folder=environment
    context=folder/'internal/personal_runtime_context.json';before=context.read_bytes()
    profile_path=root/'competitions/example/execution_profile.yaml';before_profile=profile_path.read_bytes()
    with patch('research_agent.execution_environment.probe_runtime',return_value=unavailable()):
        result=check_or_bind_runtime('example','trial_002',sys.executable,bind=True)
    assert not result['bound'] and context.read_bytes()==before and profile_path.read_bytes()==before_profile
    assert not (folder/'internal/environment_revisions').exists()


def test_only_explicit_ready_bind_updates_python_and_preserves_old_context(environment):
    root,profile,folder=environment
    context=folder/'internal/personal_runtime_context.json';before=context.read_bytes()
    candidate=root/'prepared-python.exe';candidate.write_text('fixture executable; never executed')
    with patch('research_agent.execution_environment.probe_runtime',return_value=ready()):
        assert not check_or_bind_runtime('example','trial_002',str(candidate),bind=False)['bound']
        assert context.read_bytes()==before
        result=check_or_bind_runtime('example','trial_002',str(candidate),bind=True)
    assert result['bound']
    updated=json.loads(context.read_text(encoding='utf-8'))
    assert updated['profile']['python']==str(candidate.resolve())
    assert updated['comparison_id']=='fixed-data' and updated['manifest']=={'files':[]}
    assert (folder/'internal/environment_revisions'/result['revision_id']/'context.json').read_bytes()==before
    assert json.loads((root/'competitions/example/personal_environment.json').read_text())['python']==str(candidate.resolve())
    assert '모델 코드' not in render_environment_settings('example')


@pytest.mark.parametrize('state',['running','completed'])
def test_running_or_completed_attempt_cannot_be_rebound(environment,state):
    root,profile,folder=environment
    write(folder/'internal/execution_observation.json',{'status':state})
    with pytest.raises(ValueError),patch('research_agent.execution_environment.probe_runtime') as probe:
        check_or_bind_runtime('example','trial_002',sys.executable,bind=True)
    probe.assert_not_called()


def test_environment_request_required_and_ordinary_experiments_do_not_probe(environment):
    root,profile,folder=environment
    with patch('research_agent.execution_environment.probe_runtime') as probe:
        assert check_execution_environment('different-experiment','trial_001',profile=profile)=={'status':'not_required'}
        assert guard_execution_environment('different-experiment','trial_001',profile=profile) is None
    probe.assert_not_called()
    with pytest.raises(ValueError):check_or_bind_runtime('../example','trial_002',sys.executable)


def test_reports_remain_in_history_and_display_uses_preparation_state(environment):
    from research_agent.cli_app import _display_state,_progress_status_text
    from research_agent.web_app import _effective_trial_status,trial_status_badge
    root,profile,folder=environment
    with patch('research_agent.execution_environment.probe_runtime',side_effect=[unavailable(),ready()]):
        assert check_execution_environment('example','trial_002')['status']=='preparation_required'
        assert '환경 준비 필요' in render_environment_settings('example')
        assert check_execution_environment('example','trial_002')['status']=='ready'
    assert len((folder/'internal/execution_environment_checks.jsonl').read_text(encoding='utf-8').splitlines())==2
    loop={'status':'failed','error':PREPARATION_REQUIRED,'next_trial':'trial_002'}
    assert _display_state(None,loop,[])=='환경 준비 필요'
    assert '실행 환경 준비 필요' in _progress_status_text(loop)
    assert _effective_trial_status('trial_002','failed',{'loop':loop})=='environment_preparation_required'
    assert '환경 준비 필요' in trial_status_badge('environment_preparation_required')


def test_real_cpu_readiness_probe_does_not_train_or_import_workspace_model(tmp_path,monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    report=probe_runtime(sys.executable,{'target':'cpu'})
    assert report['status']=='ready' and report['selected_device']=='cpu'
    assert report['python']==sys.executable


def test_existing_device_failure_is_ignored_once_runtime_becomes_ready(environment):
    from scripts import generic_workspace_auto_loop as loop
    _,_,folder=environment
    write(folder/'workspace_run.json',{'status':'failed','failure':{'error':'Requested XPU training is unavailable'}})
    # A saved machine failure must not become runtime_repair feedback again.
    with patch('research_agent.execution_environment.probe_runtime',return_value=ready()),patch.object(loop,'save_loop_state'),patch.object(loop,'generate_data_loader',return_value={'status':'blocked'}) as loader:
        result=loop.run_contract_code_writer_trial('example','trial_002',model='test',provider='openai',allow_api=True,trial_llm_calls=None,strategy_calls_today=None)
    loader.assert_called_once()
    assert result['status']=='data_loader_blocked'


def test_http_environment_action_requires_capability_and_does_not_start_training(environment):
    import http.client,threading
    from urllib.parse import urlencode
    from research_agent.desktop_app import create_server
    _,_,folder=environment
    before=(folder/'internal/personal_runtime_context.json').read_bytes()
    with create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        body=urlencode({'experiment_id':'example','trial_id':'trial_002','python':sys.executable,'environment_action':'check'})
        try:
            client.request('POST','/_desktop/environment-check',body=body,headers={'Content-Type':'application/x-www-form-urlencoded'})
            response=client.getresponse();response.read();assert response.status==403
            with patch('research_agent.execution_environment.probe_runtime',return_value=ready()),patch('research_agent.cli_app.start_experiment') as start:
                client.request('POST','/_desktop/environment-check',body=body,headers={'Content-Type':'application/x-www-form-urlencoded','Cookie':f'{server.cookie_name}={server.access_token}','Origin':f'http://127.0.0.1:{server.server_port}'})
                response=client.getresponse();response.read();assert response.status in {302,303}
                start.assert_not_called()
            assert (folder/'internal/personal_runtime_context.json').read_bytes()==before
        finally:
            client.close();server.shutdown();thread.join(timeout=5)
