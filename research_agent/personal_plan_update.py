"""Persisted, non-training plan refresh jobs for the local settings editor."""
import os
from pathlib import Path
import threading
from uuid import uuid4

from .cli_app import load_json, save_json_atomic, loop_state_path, _reconcile_dead_loop_process
from .paths import competition_dir
from .store import now_iso

_lock = threading.Lock()
_running = set()
_gates = {}


def gate_for(experiment):
    with _lock:
        return _gates.setdefault(experiment, threading.RLock())


def job_path(experiment):
    from .personal_experiment import load_registration
    if not load_registration(experiment):
        raise ValueError('등록된 개인 실험을 확인하세요.')
    return competition_dir(experiment) / 'personal_plan_update.json'


def request_update(experiment):
    from .personal_experiment import next_settings_trial
    record = {'token':uuid4().hex, 'trial_id':next_settings_trial(experiment)[0], 'status':'pending',
              'message':'설정은 저장됐습니다. 다음 회차 계획을 갱신합니다.', 'updated_at':now_iso()}
    with _lock:
        save_json_atomic(job_path(experiment), record)
    resume_update(experiment)
    return record


def resume_update(experiment):
    with _lock:
        record = load_json(job_path(experiment))
        if not record or record['status'] not in {'pending', 'running', 'waiting'} or experiment in _running:
            return
        from .process_status import process_is_running
        owner = record.get('owner_pid')
        if record['status'] == 'running' and owner and owner != os.getpid() and process_is_running(owner):
            return
        if record['status'] == 'waiting':
            loop = _reconcile_dead_loop_process(load_json(loop_state_path()))
            if loop.get('competition') == experiment and loop.get('status') in {'starting','running','resuming'}:
                return
        _running.add(experiment)
    threading.Thread(target=_worker, args=(experiment,), daemon=True).start()


def _worker(experiment):
    with gate_for(experiment):
        _perform_update(experiment)


def _perform_update(experiment):
    record = load_json(job_path(experiment))
    token = record['token']
    try:
        loop = _reconcile_dead_loop_process(load_json(loop_state_path()))
        from .personal_trial_context import frozen_context
        if frozen_context(experiment, record['trial_id']):
            record.update(status='ready', message='변경 내용이 해당 회차의 고정된 실행 조건에 반영됐습니다.')
        elif loop.get('competition') == experiment and loop.get('status') in {'starting','running','resuming'}:
            record.update(status='waiting', message='변경을 저장했습니다. 현재 회차 종료 후 다음 회차 계획에 반영합니다.')
        else:
            record.update(status='running', owner_pid=os.getpid(), message='데이터·실행 환경을 확인하고 다음 회차 계획을 갱신하고 있습니다.')
            with _lock:
                if load_json(job_path(experiment)).get('token') != token:
                    return
                save_json_atomic(job_path(experiment), record)
            from .personal_runtime import prepare_personal_runtime
            from .execution_profile import load_execution_profile
            from .demo_one_cycle import prepare_workspace_trial_plan
            try:
                profile = load_execution_profile(experiment)
            except (OSError, ValueError):
                profile = {}
            environment = load_json(competition_dir(experiment) / 'personal_environment.json')
            ready = prepare_personal_runtime(experiment, trial_id=record['trial_id'],
                        python=environment.get('python') or profile.get('python'))
            if ready['status'] != 'ready':
                raise ValueError('실행 환경 확인이 필요합니다: ' + ', '.join(ready.get('issues', [])))
            from .personal_experiment import next_settings_trial
            source = next_settings_trial(experiment)[1]
            plan = prepare_workspace_trial_plan(experiment, record['trial_id'], source_trial_id=source,
                                                allow_api=True, force_replan=True)
            if plan.get('plan', {}).get('status') != 'ready':
                raise ValueError('계획의 확인 항목을 해결해야 합니다: ' + ', '.join(plan.get('plan', {}).get('issues', [])))
            from .state_db_sync import sync_competition_state_db
            from .web_app import _invalidate_experiments_cache, _trial_table_cache_lock, _trial_table_cache
            sync_competition_state_db(experiment)
            _invalidate_experiments_cache()
            with _trial_table_cache_lock:
                _trial_table_cache.pop(experiment, None)
            record.update(status='ready', message='저장한 설정과 데이터로 다음 회차 계획 갱신을 완료했습니다.')
    except Exception as error:
        record.update(status='failed', message='설정은 저장됐습니다. 계획 갱신을 다시 시도하세요. ' + str(error)[-600:])
    finally:
        with _lock:
            latest = load_json(job_path(experiment))
            same = latest.get('token') == token
            if same:
                record['updated_at'] = now_iso()
                save_json_atomic(job_path(experiment), record)
            _running.discard(experiment)
        if not same:
            resume_update(experiment)


def public_status(experiment):
    resume_update(experiment)
    record = load_json(job_path(experiment))
    return {key:record.get(key) for key in ('status','message','trial_id','updated_at')}
