"""Bounded runtime readiness checks. No model imports, installs or training."""
from datetime import datetime, timezone
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from execution_core.observation import atomic_json
from .paths import trial_dir

PREPARATION_REQUIRED = 'execution_environment_preparation_required'
PROBE_PREFIX = 'RESEARCH_AGENT_ENVIRONMENT '

# Run in the configured learning Python, not the desktop UI's interpreter.
# Only a single tensor allocation is tested; this is no model/throughput test.
PROBE = r'''
import json,sys,platform
from pathlib import Path
request=json.loads(sys.argv[1])
result={'python':sys.executable,'python_version':platform.python_version(),
        'system':platform.system(),'machine':platform.machine(),'jetson':False,
        'backend_availability':{},'selected_device':None}
if platform.system()=='Linux':
    try:result['jetson']=Path('/etc/nv_tegra_release').is_file() or 'jetson' in Path('/proc/device-tree/model').read_text(errors='replace').lower()
    except OSError:pass
target=request['target']
if (request.get('platform')=='jetson' or target=='jetson') and not result['jetson']:
    result.update(status='preparation_required',reason='target_host_mismatch')
else:
    try:
        import torch
        result.update(torch_version=str(torch.__version__),cuda_build=getattr(torch.version,'cuda',None),xpu_build=getattr(torch.version,'xpu',None))
        candidates=['cuda','xpu','mps'] if target=='gpu' else ['cuda','cpu'] if target=='jetson' else [target]
        errors={}
        for backend in candidates:
            api=getattr(torch.backends,'mps',None) if backend=='mps' else getattr(torch,backend,None)
            available=backend=='cpu' or bool(api and api.is_available())
            result['backend_availability'][backend]=available
            if not available:continue
            try:
                torch.zeros(1,device=backend).sum().item()
                result.update(status='ready',selected_device=backend,reason='device_initialization_passed')
                break
            except Exception as error:errors[backend]=str(error)[-800:]
        if result.get('status')!='ready':
            result.update(status='preparation_required',reason='device_initialization_failed' if errors else 'requested_device_unavailable',initialization_errors=errors)
            if target=='xpu' and result.get('xpu_build') is None:result['reason']='pytorch_without_xpu'
    except ModuleNotFoundError as error:
        if target=='cpu' and error.name=='torch' and not request.get('requires_torch'):
            result.update(status='ready',selected_device='cpu',reason='python_cpu_available',torch_available=False)
        else:result.update(status='preparation_required',reason='runtime_dependency_missing',detail=str(error)[-800:])
    except Exception as error:result.update(status='preparation_required',reason='runtime_import_failed',detail=str(error)[-800:])
print('RESEARCH_AGENT_ENVIRONMENT '+json.dumps(result,ensure_ascii=False),flush=True)
'''


def requested_environment(competition, trial):
    from .user_insight_policy import _insight_for_target_trial
    from .insight_requests import is_environment_axis
    row=_insight_for_target_trial(competition,trial)
    if not row or not is_environment_axis(row.get('axis')):return None
    request=(row.get('interpretation') or {}).get('execution_request') or {}
    if not request.get('researcher_requested'):return None
    return {**request,'insight_id':row['insight_id']}


def probe_runtime(python,request,*,timeout=30):
    if request.get('target') not in {'cpu','gpu','cuda','xpu','mps','jetson'}:
        return {'status':'preparation_required','reason':'target_requires_clarification'}
    try:
        with tempfile.TemporaryDirectory(prefix='ra-env-') as cwd:
            result=subprocess.run([str(python),'-c',PROBE,json.dumps(request)],cwd=cwd,
                                  capture_output=True,text=True,encoding='utf-8',errors='replace',
                                  timeout=timeout,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            return {'status':'preparation_required','reason':'runtime_probe_failed','returncode':result.returncode,'detail':result.stderr[-1000:]}
        for line in reversed(result.stdout.splitlines()):
            if line.startswith(PROBE_PREFIX):
                value=json.loads(line[len(PROBE_PREFIX):])
                if isinstance(value,dict) and value.get('status') in {'ready','preparation_required'}:
                    if value['status']=='ready':
                        from .insight_requests import device_matches
                        if not device_matches({'device':value.get('selected_device'),'jetson':value.get('jetson')},request):
                            return {**value,'status':'preparation_required','reason':'requested_device_unavailable'}
                    return value
        return {'status':'preparation_required','reason':'runtime_probe_failed','returncode':result.returncode,'detail':result.stderr[-1000:]}
    except subprocess.TimeoutExpired:return {'status':'preparation_required','reason':'runtime_probe_timeout'}
    except (OSError,ValueError) as error:return {'status':'preparation_required','reason':'runtime_cannot_start','detail':str(error)[-800:]}


def readiness_message(report):
    reasons={'pytorch_without_xpu':'현재 PyTorch는 XPU 지원 빌드가 아닙니다.',
             'requested_device_unavailable':'요청한 장치를 현재 Python 환경에서 사용할 수 없습니다.',
             'device_initialization_failed':'장치가 감지됐지만 작은 텐서 연산에 실패했습니다. 런타임·드라이버 호환성을 확인하세요.',
             'target_host_mismatch':'현재 실행 호스트가 요청한 Jetson 환경이 아닙니다.',
             'runtime_dependency_missing':'선택한 Python에 필요한 실행 라이브러리가 없습니다.',
             'runtime_import_failed':'실행 라이브러리를 불러오지 못했습니다.',
             'runtime_cannot_start':'선택한 Python을 실행하지 못했습니다.',
             'runtime_probe_timeout':'실행 환경 확인 시간이 초과됐습니다.',
             'runtime_probe_failed':'실행 환경 점검 프로세스가 정상 결과를 반환하지 않았습니다.',
             'target_requires_clarification':'사용할 장치·플랫폼을 구체적으로 지정해야 합니다.',
             'device_unavailable_at_execution':'실행 중 장치·런타임 문제를 확인했습니다. 모델 코드 재작성 대신 실행 환경을 준비해야 합니다.'}
    if report.get('status')=='ready':return '선택한 Python에서 요청 장치의 초기 동작을 확인했습니다. 모델의 전체 연산 지원은 실제 실행에서 추가 확인합니다.'
    return reasons.get(report.get('reason'),'요청한 실행 환경 준비가 필요합니다.')


def _write_report(competition,trial,report):
    folder=trial_dir(competition,trial)/'internal'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'execution_environment_checks.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(report,ensure_ascii=False)+'\n')
    atomic_json(folder/'execution_environment_check.json',report)


def check_execution_environment(competition,trial,*,profile=None,python=None,persist=True):
    request=requested_environment(competition,trial)
    if request is None:return {'status':'not_required'}
    if profile is None:
        from .execution_profile import load_execution_profile
        profile=load_execution_profile(competition)
    executable=str(python or profile.get('python') or '')
    import ast
    requires_torch=False
    try:
        tree=ast.parse((Path(profile['project_root'])/'model.py').read_text(encoding='utf-8-sig'))
        requires_torch=any((isinstance(node,ast.Import) and any(alias.name.split('.')[0]=='torch' for alias in node.names)) or (isinstance(node,ast.ImportFrom) and (node.module or '').split('.')[0]=='torch') for node in ast.walk(tree))
    except (KeyError,OSError,SyntaxError):pass
    report={**probe_runtime(executable,{**request,'requires_torch':requires_torch}),'competition':competition,'trial_id':trial,
            'request':request,'configured_python':executable,'checked_at':datetime.now(timezone.utc).isoformat(),
            'installation_performed':False,'requires_approval_for_installation':True}
    report['message']=readiness_message(report)
    report['preparation_steps']=([] if report['status']=='ready' else [
        '기존 학습 환경을 보존하고, 필요한 장치를 지원하는 별도 Python 환경을 준비하세요.',
        '패키지·드라이버 설치가 필요하면 변경 내용을 검토하고 승인한 뒤 진행하세요. 이 점검은 설치하지 않습니다.',
        '실험 설정의 실행 환경 점검에서 준비된 Python을 검사·연결한 뒤 같은 회차를 다시 실행하세요.'])
    if persist:_write_report(competition,trial,report)
    return report


def blocked_result(competition,trial,report):
    return {'competition':competition,'trial_id':trial,'status':PREPARATION_REQUIRED,
            'failed_stage':'execution_environment','issues':[report.get('message') or readiness_message(report)],
            'environment_check':report,'next_action':'prepare-execution-environment'}


def guard_execution_environment(competition,trial,*,profile=None):
    report=check_execution_environment(competition,trial,profile=profile)
    return blocked_result(competition,trial,report) if report['status']=='preparation_required' else None


def is_environment_failure(result):
    if result.get('status')==PREPARATION_REQUIRED:return True
    run=result.get('workspace_run') or result
    failure=run.get('failure') or {}
    if failure.get('failure_type')=='resource_gpu_missing':return True
    text=str(failure.get('error') or run.get('error') or '').lower()
    return any(marker in text for marker in (
        'requested xpu training is unavailable','torch not compiled with xpu','torch not compiled with cuda',
        'no cuda gpus are available','found no nvidia driver','not compiled with xpu support',
        "not implemented for 'xpu'",'not implemented for xpu',"no module named 'torch'"))


def classify_execution_environment_failure(competition,trial,result):
    request=requested_environment(competition,trial)
    if request is None or not is_environment_failure(result):return None
    run=result.get('workspace_run') or result
    error=str((run.get('failure') or {}).get('error') or run.get('error') or '')
    report={'status':'preparation_required','reason':'device_unavailable_at_execution','request':request,
            'competition':competition,'trial_id':trial,'checked_at':datetime.now(timezone.utc).isoformat(),
            'runtime_error':error[-1600:],'installation_performed':False,'requires_approval_for_installation':True}
    report['message']=readiness_message(report)
    _write_report(competition,trial,report)
    return {**blocked_result(competition,trial,report),'workspace_run':run}
