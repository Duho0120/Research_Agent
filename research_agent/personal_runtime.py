"""Prepare registered personal data for the existing workspace trial loop."""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys
import subprocess
from uuid import uuid4

LEGACY_LOADER_HASHES={'2cedca79ef0c4d30fad00470450551280431b7a81a820de80b47db0ca9dc1603'}

from . import simple_yaml
from .cli_app import load_json, loop_state_path, save_json_atomic
from .execution_profile import validate_execution_profile
from .defaults import DEFAULT_STATE
from .paths import competition_dir, project_root
from .personal_experiment import draft_values, load_registration, settings_for_planner, next_settings_trial
from .personal_trial_context import frozen_context, freeze_context, digest
from .store import load_state, save_state, write_text


def prepare_personal_runtime(experiment_id, *, python=None, trial_id=None, freeze=False, worker=False):
    first_plan = load_registration(experiment_id)
    if not first_plan or first_plan['status'] != 'planned':
        raise ValueError('등록 내용을 확인하고 등록을 확정하세요.')
    loop = load_json(loop_state_path())
    if (loop.get('competition') == experiment_id and loop.get('status') in {'starting', 'running', 'resuming'}
            and not (worker and trial_id == loop.get('current_trial'))):
        raise ValueError('실행 중인 회차가 끝난 뒤 데이터를 준비하세요.')
    trial_id = trial_id or next_settings_trial(experiment_id)[0]
    saved = frozen_context(experiment_id, trial_id)
    if saved:
        return _restore_runtime(experiment_id, saved)
    from .paths import trial_dir
    from .trial_artifacts import trial_artifact_exists
    out_dir = trial_dir(experiment_id, trial_id)
    if freeze and any(trial_artifact_exists(out_dir, name) for name in ('workspace_run.json', 'metrics.json')):
        raise ValueError('이전 실행의 고정 조건 기록이 없습니다. 기존 회차를 덮어쓰지 말고 새 회차에서 실행하세요.')
    context = settings_for_planner(experiment_id, trial_id)
    settings = context['settings']
    sources = draft_values(experiment_id, first_plan)
    inputs = [Path(item['local_path']) for item in context['datasets']]
    files = set()
    for source in inputs:
        if not source.exists():
            raise ValueError('첨부 데이터 경로를 찾을 수 없습니다: ' + str(source))
        files.update(source.rglob('*.csv') if source.is_dir() else [source])
    if not files:
        raise ValueError('학습할 CSV 데이터를 먼저 첨부하세요.')
    workspace = project_root() / 'personal_workspaces' / experiment_id
    old = load_json(workspace / 'data/manifest.json')
    manifest = _build_manifest(sorted(files), settings, previous=old)
    metric = re.sub(r'[^a-z0-9]', '', settings['metric'].split(',')[0].casefold())
    metric = {'macrof1': 'macro_f1', 'f1': 'macro_f1', 'accuracy': 'accuracy',
              'rmse': 'rmse', 'mae': 'mae', 'rmsle': 'rmsle'}.get(metric)
    if metric is None:
        raise ValueError('실행할 주 평가 지표를 Macro F1, Accuracy, RMSE, MAE, RMSLE 중 하나로 지정하세요.')
    runtime = Path(python or sys.executable).resolve()
    if not runtime.is_file():
        raise ValueError('실행할 Python 경로를 확인하세요.')
    if getattr(sys, 'frozen', False) and python is None:
        # A training environment may provide torch independently of the desktop UI.
        configured = shutil.which('python')
        if not configured or Path(configured).resolve() == runtime:
            raise ValueError('학습용 Python이 필요합니다. Python 경로를 입력한 뒤 실행을 준비하세요.')
        runtime = Path(configured).resolve()
    modules = 'import torch, numpy' if manifest['layout'] == 'skeleton' else 'import sklearn, numpy'
    try:
        probe = subprocess.run([str(runtime), '-c', modules], capture_output=True, text=True, timeout=30,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.TimeoutExpired as error:
        raise ValueError('학습용 Python 확인 시간이 초과됐습니다. 실행 환경을 확인하세요.') from error
    if probe.returncode:
        raise ValueError('학습용 Python에 필요한 라이브러리가 없습니다: ' + probe.stderr[-500:])
    data_dir = workspace / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / 'manifest.json'
    old = load_json(manifest_path)
    loader_path=workspace/'data_loader.py'
    from .personal_input_contract import framework_loader
    if (loader_path.exists() and old != manifest
            and hashlib.sha256(loader_path.read_bytes()).hexdigest() not in LEGACY_LOADER_HASHES
            and not framework_loader(loader_path.read_text(encoding='utf-8'))):
        raise ValueError('기존 사용자 정의 로더가 있습니다. 입력 변경은 데이터 로딩 회차로 명시해 진행하세요.')
    if old and old != manifest:
        versions = workspace / 'data_versions' / uuid4().hex
        versions.mkdir(parents=True)
        shutil.copy2(manifest_path, versions / 'manifest.json')
    save_json_atomic(manifest_path, manifest)
    loader = Path(__file__).with_name('personal_data_loader.py')
    loader_path=workspace/'data_loader.py'
    legacy_loader = (loader_path.exists() and hashlib.sha256(loader_path.read_bytes()).hexdigest()
                     in LEGACY_LOADER_HASHES)
    if legacy_loader:
        # This exact framework v1 template omitted __split. Preserve the file
        # and record the migration; never rewrite customized or frozen loaders.
        archive=workspace/'data_versions'/('loader-v1-'+uuid4().hex[:8])
        archive.mkdir(parents=True,exist_ok=True)
        shutil.copy2(loader_path,archive/'data_loader.py')
        save_json_atomic(archive/'migration.json',{'reason':'missing_predefined_split_metadata','previous_loader_sha256':hashlib.sha256(loader_path.read_bytes()).hexdigest()})
        context['runtime_migrations']=['프레임워크 구형 로더의 고정 분할 메타데이터(__split) 누락을 복구합니다. 분할 조건이 다른 과거 점수와 개선율을 직접 비교하지 않습니다.']
    if not loader_path.exists() or old != manifest or legacy_loader:
        shutil.copy2(loader, workspace / 'data_loader.py')
    reference = sources.get('code_path') or settings.get('code_reference', '')
    reference_path = Path(reference.strip('"')) if reference.strip('"').endswith(('.py', '.ipynb')) and '\n' not in reference else None
    if reference_path and reference_path.is_file():
        if reference_path.suffix.casefold() == '.ipynb':
            notebook = json.loads(reference_path.read_text(encoding='utf-8-sig'))
            text = '\n\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
        else:
            text = reference_path.read_text(encoding='utf-8-sig')
        write_text(workspace / 'reference_pipeline.py', text)
    from .evaluation_settings import policy
    from execution_core.progress_metadata import label_names_from_text
    profile = {
        'schema_version': '1.0', 'competition': experiment_id, 'platform': 'local_research',
        'execution_model': 'contract', 'project_root': str(workspace), 'python': str(runtime), 'data_dir': 'data',
        'target_keys': ['label'], 'metric': metric, 'target_column': 'label',
        'artifacts': {'metrics': ['outputs/metrics.json']},
        'write_scope': {'allowed': ['model.py'], 'forbidden': ['data/', 'data_loader.py', 'outputs/metrics.json', 'reference_pipeline.py']},
        'submission_mode': 'none', 'split_seed': 42,
        'split_strategy': 'predefined',
        'group_key': 'group' if manifest['layout'] == 'skeleton' else None,
        'classification_labels': manifest.get('labels'),
        'class_label_names': label_names_from_text(settings.get('label', '')),
        'objective': settings['direction'], 'personal_trial_id': trial_id,
        'personal_settings_revision': context['settings_revision'],
        'evaluation_display': policy({**settings, 'metric': metric}),
        'personal_evaluation_policy': {key: settings.get(key) for key in ('sample_unit', 'label', 'split', 'grouping')},
        'model_execution_constraints': [
            'Use only the supplied sample features. Respect the registered goal and success criteria.',
            'The first model must follow the registered model choice. For skeleton sequences, implement the requested ST-GCN with the 17-joint body graph.',
            'fit receives labeled training samples; predict_batch returns one {"label": class_id} per sample. Never train on holdout samples.',
            'The loader supplies selected feature_columns and declared input_contract metadata under sample["context"]. Declare required existing columns through input_requirements; do not read source files directly in model.py.',
            'For torch use CPU for the initial baseline unless the researcher requests a different device. Later trials preserve the accepted source trial device. Change execution environment only for an explicitly researcher-requested execution_environment axis. Log actual device and training progress.',
        ],
    }
    # A manually-set execution limit (e.g. timeout_seconds) lives only in this
    # file -- it is not part of the registration/plan data this function
    # rebuilds the profile from, so carry it forward instead of silently
    # dropping it every time the profile is regenerated.
    existing_profile = simple_yaml.load(competition_dir(experiment_id) / 'execution_profile.yaml', default={})
    if isinstance(existing_profile, dict) and existing_profile.get('timeout_seconds') is not None:
        profile['timeout_seconds'] = existing_profile['timeout_seconds']
    save_json_atomic(competition_dir(experiment_id) / 'execution_profile.yaml', profile)
    state = load_state(experiment_id)
    for key in ('current_state', 'strategy'):
        state[key] = {**deepcopy(DEFAULT_STATE[key]), **state.get(key, {})}
    state['competition'].update(metric=metric, objective=settings['direction'], platform='local_research')
    save_state(experiment_id, state)
    write_text(competition_dir(experiment_id) / 'metric.md', f'# Metric\n\n- name: {metric}\n- objective: {settings["direction"]}\n')
    write_text(competition_dir(experiment_id) / 'overview.md', settings['goal'] + '\n\n' + settings['success_criteria'])
    save_json_atomic(workspace / 'workspace_config.json', {'metric': metric, 'objective': settings['direction'],
                                                         'target_column': 'label', 'topic': settings['title']})
    summary = {key: value for key, value in manifest.items() if key != 'files'}
    summary.update(workspace=str(workspace), file_count=len(manifest['files']), metric=metric)
    context['prepared_data'] = summary
    # Input changes invalidate a saved not-yet-started plan, including dataset additions.
    context.pop('input_revision', None)
    context['input_revision'] = digest(context)
    if freeze:
        saved = freeze_context(experiment_id, trial_id, context, profile, manifest,
                               (workspace / 'data_loader.py').read_text(encoding='utf-8'))
        profile = saved['profile']
        save_json_atomic(competition_dir(experiment_id) / 'execution_profile.yaml', profile)
    save_json_atomic(competition_dir(experiment_id) / 'personal_runtime.json', summary)
    from .personal_experiment import write_first_plan_document
    write_first_plan_document(experiment_id)
    return validate_execution_profile(experiment_id)


def _restore_runtime(experiment_id, saved):
    profile, manifest = saved['profile'], saved['manifest']
    # Reuse the frozen version, never silently absorb in-place source changes.
    for record in manifest['files']:
        path = Path(record['path'])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('회차에 고정한 데이터가 변경되거나 없어졌습니다: ' + path.name)
    root = Path(profile['project_root'])
    save_json_atomic(root / 'data/manifest.json', manifest)
    write_text(root / 'data_loader.py', saved['loader'])
    reference = root / 'reference_pipeline.py'
    if saved.get('reference_pipeline') is not None:
        write_text(reference, saved['reference_pipeline'])
    elif reference.exists():
        reference.unlink()
    save_json_atomic(competition_dir(experiment_id) / 'execution_profile.yaml', profile)
    settings = saved['planner_context']['settings']
    state = load_state(experiment_id)
    state['competition'].update(metric=profile['metric'], objective=profile['objective'])
    save_state(experiment_id, state)
    write_text(competition_dir(experiment_id) / 'metric.md', f'# Metric\n\n- name: {profile["metric"]}\n- objective: {profile["objective"]}\n')
    write_text(competition_dir(experiment_id) / 'overview.md', settings['goal'] + '\n\n' + settings['success_criteria'])
    save_json_atomic(root / 'workspace_config.json', {'metric': profile['metric'], 'objective': profile['objective'],
                                                     'target_column': 'label', 'topic': settings['title']})
    save_json_atomic(competition_dir(experiment_id) / 'personal_runtime.json', saved['planner_context']['prepared_data'])
    return validate_execution_profile(experiment_id)


def _build_manifest(paths, settings, *, previous=None):
    sizes = re.findall(r'(\d+)\s*(?:프레임|frames?)', settings['sample_unit'], re.IGNORECASE)
    window = int(sizes[0]) if sizes else 30
    step = int(sizes[1]) if len(sizes) > 1 else 5
    if window < 1 or step < 1:
        raise ValueError('윈도우와 이동 프레임 수는 양수여야 합니다.')
    records, skipped = [], []
    counts = defaultdict(Counter)
    feature_columns = None
    layout = None
    labels = set()
    for path in paths:
        if path.suffix.casefold() != '.csv':
            continue
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            skeleton = 'frame_idx' in columns and 'nose_x' in columns
            target = 'label' if 'label' in columns else next((key for key in columns if key in settings['label']), None)
            if not target:
                skipped.append({'file': path.name, 'reason': 'missing_target'})
                continue
            rows = list(reader)
        if not rows or skeleton and len(rows) < window:
            skipped.append({'file': path.name, 'reason': 'insufficient_rows'})
            continue
        current_layout = 'skeleton' if skeleton else 'table'
        if layout and layout != current_layout:
            raise ValueError('동일한 입력 구조를 가진 데이터 파일만 함께 등록하세요.')
        layout = current_layout
        from .personal_input_contract import default_features
        features = default_features(columns,target,current_layout,previous)
        if any(name not in columns for name in features):raise ValueError('기존 입력 특성이 없는 파일이 있습니다: '+path.name)
        if feature_columns is not None and set(features) != set(feature_columns):
            raise ValueError('입력 컬럼이 다른 파일이 있습니다: ' + path.name)
        feature_columns = feature_columns or features
        group = re.sub(r'_C[1-4]$', '', path.stem)
        if skeleton:
            rows.sort(key=lambda row: int(float(row['frame_idx'])))
            file_labels = [int(float(rows[index]['label'])) for index in range(window - 1, len(rows), step)]
            if not set(file_labels) <= {0, 1, 2, 3}:
                raise ValueError('행동 라벨은 0, 1, 2, 3이어야 합니다: ' + path.name)
            counts[group].update(file_labels)
        else:
            file_labels = [row[target] for row in rows]
        labels.update(file_labels)
        records.append({'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'id': hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:20], 'group': group,
                        'target': target, 'row_count': len(rows)})
    if not records:
        raise ValueError('정답 컬럼이 있는 학습 데이터가 없습니다.')
    if layout == 'table' and sum(record['row_count'] for record in records) < 2:
        raise ValueError('학습과 검증을 나누려면 라벨이 있는 행이 최소 두 개 필요합니다.')
    if layout == 'skeleton':
        groups = sorted(counts)
        if len(groups) < 2:
            raise ValueError('시나리오 그룹이 최소 두 개 필요합니다.')
        random.Random(42).shuffle(groups)
        total = sum(counts.values(), Counter())
        targets = {label: total[label] * .2 for label in range(4)}
        target_total = sum(targets.values())
        def split_score(values):
            return sum(((values[label] - target) / max(target, 1)) ** 2 for label, target in targets.items()) + ((sum(values.values()) - target_total) / max(target_total, 1)) ** 2
        existing = {record['group']: record['split'] for record in (previous or {}).get('files', []) if 'split' in record}
        validation = {group for group in counts if existing.get(group) == 'holdout'}
        valid_counts = sum((counts[group] for group in validation), Counter())
        for group in sorted(groups, key=lambda name: sum(counts[name].values()), reverse=True):
            if group in existing:
                continue
            candidate = valid_counts + counts[group]
            if split_score(candidate) < split_score(valid_counts) or sum(valid_counts.values()) < .9 * target_total:
                validation.add(group)
                valid_counts = candidate
        if not validation or len(validation) == len(groups):
            raise ValueError('그룹 분할을 구성할 수 없습니다. 시나리오 구성을 확인하세요.')
        for record in records:
            record['split'] = 'holdout' if record['group'] in validation else 'train'
    else:
        old_rows = {record['id']: record for record in (previous or {}).get('files', [])}
        # Stable row identities; adding files cannot shuffle earlier rows.
        for record in records:
            old_record = old_rows.get(record['id'], {})
            if old_record and old_record.get('sha256') != record['sha256']:
                raise ValueError('기존 표 데이터가 변경됐습니다. 새 버전은 별도 파일로 추가하세요: ' + record['path'])
            prior = old_record.get('row_splits', [])
            record['row_splits'] = [prior[index] if index < len(prior) else
                                    ('holdout' if int(hashlib.sha256(f"42:{record['id']}:{index}".encode()).hexdigest()[:8], 16) % 5 == 0 else 'train')
                                    for index in range(record['row_count'])]
        partitions = [part for record in records for part in record['row_splits']]
        if not previous and len(set(partitions)) == 1:
            records[0]['row_splits'][0] = 'holdout' if partitions[0] == 'train' else 'train'
        if len({part for record in records for part in record['row_splits']}) != 2:
            raise ValueError('기존 분할을 보존하면서 학습·검증을 나눌 수 없습니다. 데이터를 추가하세요.')
    manifest = {'schema_version': 1, 'layout': layout, 'files': records, 'skipped': skipped,
            'feature_columns': feature_columns, 'target_column': records[0]['target'], 'task_type': settings['task_type'],
            'labels': [0, 1, 2, 3] if layout == 'skeleton' else (sorted(labels) if settings['task_type'] == 'classification' else None),
            'window_size': window, 'step_size': step,
            'train_groups': sum(1 for group in counts if group not in validation) if layout == 'skeleton' else None,
            'validation_groups': len(validation) if layout == 'skeleton' else None,
            'train_class_counts': {str(label): count for label, count in (total - valid_counts).items()} if layout == 'skeleton' else None,
            'validation_class_counts': {str(label): count for label, count in valid_counts.items()} if layout == 'skeleton' else None}
    from .personal_input_contract import catalog_from_manifest
    manifest['data_catalog']=catalog_from_manifest(manifest)
    if (previous or {}).get('input_contract'):manifest['input_contract']=deepcopy(previous['input_contract'])
    return manifest
