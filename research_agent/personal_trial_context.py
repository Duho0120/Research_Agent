"""Frozen personal-trial inputs and conservative evaluation comparability."""
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
from pathlib import Path

from .paths import trial_dir, experiment_dir


_comparison_view_cache = ContextVar('comparison_view_cache', default=None)


@contextmanager
def comparison_read_scope():
    """Reuse read-only comparison inputs for one render, never across requests.

    Execution and best-selection calls outside this scope stay uncached. A new
    page request always sees new files, and concurrent requests have own caches.
    """
    if _comparison_view_cache.get() is not None:
        yield
        return
    token = _comparison_view_cache.set({})
    try:
        yield
    finally:
        _comparison_view_cache.reset(token)


def _view_read(namespace, key, read):
    cache = _comparison_view_cache.get()
    if cache is None:
        return read()
    entries = cache.setdefault(namespace, {})
    if key not in entries:
        entries[key] = read()
    return entries[key]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def context_path(experiment, trial):
    if not re.fullmatch(r'trial_\d+', trial):
        raise ValueError('회차 식별자를 확인하세요.')
    return trial_dir(experiment, trial) / 'internal' / 'personal_runtime_context.json'


def frozen_context(experiment, trial):
    path = context_path(experiment, trial)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def comparison_id(profile, manifest, loader):
    # Conservatively separate changed datasets, loaders and evaluation policies.
    from .personal_input_contract import framework_loader
    known_loader=framework_loader(loader)
    evaluation_manifest=({key:manifest.get(key) for key in ('layout','task_type','files','target_column','labels','window_size','step_size')} if known_loader else manifest)
    return digest({'metric': profile['metric'], 'objective': profile['objective'],
                   'target_keys': profile['target_keys'], 'manifest': evaluation_manifest,
                   'loader_sha256': 'framework-fixed-sample-membership-v1' if known_loader else hashlib.sha256(loader.encode('utf-8')).hexdigest(),
                   'evaluation_policy': profile.get('personal_evaluation_policy'),
                   # Display names are presentation, not the meaning of targets.
                   # Label semantics remain in the evaluation policy and label IDs.
                   'classification_labels': profile.get('classification_labels'),
                   'split': {key: profile.get(key) for key in
                             ('split_strategy', 'split_seed', 'holdout_ratio', 'group_key', 'time_key')}})


def comparison_key(experiment, trial, metrics):
    """Read historical conditions without rewriting measured results or snapshots."""
    if _comparison_view_cache.get() is None:
        return _comparison_key(experiment, trial, metrics)
    cache_key = (str(experiment_dir(experiment)), trial,
                 digest(metrics.get('personal_comparison_id')), digest(metrics.get('split') or {}))
    return _view_read('conditions', cache_key,
                      lambda: _comparison_key(experiment, trial, metrics))


def _comparison_key(experiment, trial, metrics):
    key = metrics.get('personal_comparison_id')
    if not key:
        return None
    record = frozen_context(experiment, trial)
    # Only trust a snapshot demonstrably attached to this measured result.
    if not record or record.get('comparison_id') != key:
        return ('legacy', key)
    try:
        condition = comparison_id(record['profile'], record['manifest'], record['loader'])
    except (KeyError, TypeError):
        return ('legacy', key)
    # Actual validation membership wins over a plan claiming the same split.
    return ('conditions-v2', condition, digest(metrics.get('split') or {}))


def same_evaluation_conditions(experiment, left_trial, left, right_trial, right):
    left_key = comparison_key(experiment, left_trial, left)
    return left_key is not None and left_key == comparison_key(experiment, right_trial, right)


def freeze_context(experiment, trial, context, profile, manifest, loader, *, reference=False):
    from .cli_app import save_json_atomic
    record = {'schema_version': 1, 'trial_id': trial, 'planner_context': deepcopy(context),
              'profile': deepcopy(profile), 'manifest': deepcopy(manifest), 'loader': loader}
    path = Path(profile['project_root']) / 'reference_pipeline.py'
    record['reference_pipeline'] = (path.read_text(encoding='utf-8') if path.exists() else None) if reference is False else reference
    record['comparison_id'] = comparison_id(profile, manifest, loader)
    record['input_contract_id'] = (manifest.get('input_contract') or {}).get('id')
    record['profile']['personal_comparison_id'] = record['comparison_id']
    save_json_atomic(context_path(experiment, trial), record)
    return record


def seal_execution_context(experiment, trial, profile):
    """Keep an accepted data-loading-axis revision for retries of this trial."""
    record = frozen_context(experiment, trial)
    if not record:
        return None
    for key in ('personal_trial_id', 'personal_settings_revision', 'metric', 'objective', 'python', 'target_keys',
                'evaluation_display', 'class_label_names', 'split_strategy', 'split_seed', 'classification_labels', 'group_key', 'personal_evaluation_policy'):
        if profile.get(key) != record['profile'].get(key):
            raise ValueError('회차에 고정한 실행 설정과 현재 프로필이 다릅니다: ' + key)
    root = Path(profile['project_root'])
    if json.loads((root / 'data/manifest.json').read_text(encoding='utf-8')) != record['manifest']:
        raise ValueError('회차에 고정한 데이터 목록과 현재 입력이 다릅니다.')
    for item in record['manifest']['files']:
        path = Path(item['path'])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('회차에 고정한 원본 데이터가 변경됐습니다: ' + path.name)
    loader = (root / 'data_loader.py').read_text(encoding='utf-8')
    return freeze_context(experiment, trial, record['planner_context'], record['profile'], record['manifest'], loader,
                          reference=record.get('reference_pipeline'))


def is_personal(experiment):
    from .personal_experiment import load_registration
    return load_registration(experiment) is not None


def comparable_metrics(experiment, trial, metrics):
    """Missing historical condition metadata never means equal conditions."""
    key = metrics.get('personal_comparison_id')
    if not key:
        return []
    records = []
    root = experiment_dir(experiment)
    folders = _view_read('folders', str(root), lambda: sorted(root.glob('trial_*')))
    for folder in folders:
        if not re.fullmatch(r'trial_\d+', folder.name) or int(folder.name[6:]) >= int(trial[6:]):
            continue
        path = folder / 'metrics.json'
        if path.exists():
            previous = _view_read('metrics', str(path), lambda: json.loads(path.read_text(encoding='utf-8')))
            if same_evaluation_conditions(experiment, trial, metrics, folder.name, previous):
                records.append(previous)
    return records


def best_comparable(experiment, trial, metrics):
    records = [item for item in comparable_metrics(experiment, trial, metrics) if item.get('cv_score') is not None]
    if not records:
        return None
    best = sorted(records, key=lambda item: float(item['cv_score']), reverse=metrics.get('objective') != 'minimize')[0]
    return {'trial_id': best.get('trial_id') or best.get('trial'), 'cv_score': best['cv_score'],
            'personal_comparison_id': metrics['personal_comparison_id']}
