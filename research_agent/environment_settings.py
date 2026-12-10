"""Explicitly connect a verified local runtime; never install software."""
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import re
from uuid import uuid4
from execution_core.observation import atomic_json
from .paths import competition_dir,trial_dir
from .execution_environment import check_execution_environment,requested_environment


def _json(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def _editable(competition,trial):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',competition or '') or not re.fullmatch(r'trial_\d+',trial or ''):raise ValueError('등록된 실험과 회차를 선택하세요.')
    from .cli_app import load_json,loop_state_path
    loop=load_json(loop_state_path())
    if loop.get('competition')==competition and loop.get('status') in {'starting','running','resuming'}:raise ValueError('실행 중인 회차가 끝난 뒤 환경을 연결하세요.')
    folder=trial_dir(competition,trial)
    if not folder.is_dir() or (folder/'metrics.json').exists():raise ValueError('완료되지 않은 기존 회차만 환경을 연결할 수 있습니다.')
    observation=_json(folder/'internal/execution_observation.json')
    if observation.get('status')=='completed':raise ValueError('완료된 실행 환경은 변경하지 않습니다.')
    if observation.get('status')=='running':raise ValueError('실행 중인 관찰 기록이 있습니다. 실행이 종료된 뒤 환경을 연결하세요.')
    if not requested_environment(competition,trial):raise ValueError('이 회차에 연구자가 요청한 실행 환경 변경이 없습니다.')


def check_or_bind_runtime(competition,trial,python,*,bind=False):
    _editable(competition,trial)
    if not python.strip():raise ValueError('점검할 학습용 Python 경로를 입력하세요.')
    python=str(Path(python.strip().strip('"')).expanduser().resolve())
    report=check_execution_environment(competition,trial,python=python)
    if not bind or report['status']!='ready':return {**report,'bound':False}
    # Re-check state after the bounded subprocess: a run may have started meanwhile.
    _editable(competition,trial)
    request=requested_environment(competition,trial)
    if request!=report['request']:raise ValueError('점검 중 요청이 바뀌었습니다. 현재 요청으로 다시 점검하세요.')
    from .personal_trial_context import context_path
    context=context_path(competition,trial)
    profile_path=competition_dir(competition)/'execution_profile.yaml'
    environment_path=competition_dir(competition)/'personal_environment.json'
    from .execution_profile import load_execution_profile
    previous_profile=load_execution_profile(competition);previous_context=_json(context);previous_environment=_json(environment_path)
    if not previous_profile:raise ValueError('기존 실행 프로필을 먼저 준비하세요.')
    revision=uuid4().hex[:12]
    archive=trial_dir(competition,trial)/'internal/environment_revisions'/revision
    archive.mkdir(parents=True)
    # Preserve the failed attempt's original context and runtime references.
    for name,path in [('profile.json',profile_path),('context.json',context),('environment.json',environment_path)]:
        if path.exists():archive.joinpath(name).write_bytes(path.read_bytes())
    updated_profile={**previous_profile,'python':python}
    updated_context=deepcopy(previous_context)
    if updated_context:
        updated_context['profile']['python']=python
        updated_context['environment_revision_id']=revision
    receipt={'revision_id':revision,'trial_id':trial,'approved_by':'explicit_runtime_connection',
             'previous_python':previous_profile.get('python'),'python':python,'environment_check':report,
             'installation_performed':False}
    atomic_json(archive/'connection.json',receipt)
    try:
        if updated_context:atomic_json(context,updated_context)
        atomic_json(profile_path,updated_profile)
        atomic_json(environment_path,{**previous_environment,'python':python})
        atomic_json(trial_dir(competition,trial)/'internal/execution_environment_binding.json',receipt)
    except OSError:
        # Restore all prior references if one of the small atomic writes fails.
        if previous_context:atomic_json(context,previous_context)
        atomic_json(profile_path,previous_profile)
        atomic_json(environment_path,previous_environment)
        raise
    return {**report,'bound':True,'revision_id':revision}


def render_environment_settings(competition):
    from .user_insight_policy import latest_user_insight_record,insight_target_trial
    row=latest_user_insight_record(competition)
    if not row or row.get('axis')!='execution_environment':return ''
    trial=insight_target_trial(row)
    if not trial or not trial_dir(competition,trial).is_dir():return ''
    report=_json(trial_dir(competition,trial)/'internal/execution_environment_check.json')
    from .execution_profile import load_execution_profile
    try:profile=load_execution_profile(competition)
    except (OSError,ValueError):profile={}
    python=report.get('configured_python') or profile.get('python') or ''
    message=report.get('message') or '코드 작성 전에 요청 장치를 사용할 수 있는지 점검합니다.'
    status='환경 사용 가능' if report.get('status')=='ready' else '환경 준비 필요' if report else '점검 전'
    detail=' · '.join(str(item) for item in [report.get('torch_version'),report.get('selected_device')] if item)
    return f'''<section id="execution-environment-settings"><h2>실행 환경 점검 · {int(trial[6:])}회차</h2>
      <p role="status">{escape(status)} · {escape(message)}</p><p>{escape(detail)}</p>
      <p>기존 환경은 보존됩니다. 아래 연결은 Python 경로만 변경하며, 패키지·드라이버 설치나 학습은 시작하지 않습니다.</p>
      <form action="/_desktop/environment-check" method="post" class="stack">
        <input type="hidden" name="experiment_id" value="{escape(competition)}"><input type="hidden" name="trial_id" value="{escape(trial)}">
        <label>준비된 학습용 Python 경로<input name="python" value="{escape(python)}" required></label>
        <div><button name="environment_action" value="check" class="secondary">환경 점검</button>
        <button name="environment_action" value="bind">점검 후 이 회차에 연결</button></div>
      </form><p>설치가 필요하면 변경 내용을 검토·승인한 뒤 별도로 준비하고, 같은 회차에서 다시 점검하세요.</p></section>'''
