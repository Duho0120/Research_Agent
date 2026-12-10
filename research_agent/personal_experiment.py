"""Local personal experiment registration, dataset inputs, and planning."""
from __future__ import annotations

import ast
import csv
from itertools import islice
import json
from pathlib import Path
import re
from uuid import uuid4

from .cli_app import load_json, loop_state_path, next_trial_id, save_json_atomic
from .execution_profile import PERSONAL_PLATFORM
from .paths import competition_dir, trial_dir
from .state_db import list_trials
from .store import now_iso, save_state, write_text


FIRST_TRIAL = "trial_001"
PLAN_FILE = "personal_plan.json"
DATASET_SCOPES = {"baseline": "기준 회차 데이터", "followup": "후속 회차에서 검토"}
DATA_TYPES = {
    "table": "표 데이터",
    "image": "이미지",
    "audio": "음성·오디오",
    "other": "기타",
}
TASK_TYPES = {"classification": "분류", "regression": "수치 예측", "other": "기타"}
IDENTIFIER = re.compile(r"personal-[0-9a-f]{32}")
FIELDS = (
    "title", "goal", "task_type", "success_criteria", "metric", "direction", "data_type",
    "data_description", "data_path", "sample_unit", "label", "split", "grouping",
    "code_path", "code_reference", "interest_metrics", "focus_classes", "class_metrics",
)
from .evaluation_settings import EXTRA_FIELDS

EDITABLE_SETTINGS = {
    **EXTRA_FIELDS,
    "goal": "목표", "success_criteria": "성공 기준", "metric": "주 평가 지표",
    "direction": "개선 방향", "data_description": "데이터셋 설명", "sample_unit": "샘플 단위",
    "label": "예측 대상과 정답 위치", "split": "학습·검증 분할", "grouping": "그룹 기준",
    "code_reference": "재현할 코드 설정",
}
UNSTARTED_TRIAL_STATUSES = {"draft", "planned", "discovered"}


def registration_values(form: dict[str, list[str]]) -> dict[str, str]:
    return {name: (form.get(name) or [""])[0].strip() for name in FIELDS}


def _local_path(value: str, label: str) -> Path | None:
    if not value:
        return None
    path = Path(value.strip('"')).expanduser()
    if not path.is_absolute() or not path.exists():
        raise ValueError(f"{label}에 접근할 수 있는 로컬 절대 경로를 입력하세요.")
    return path.resolve()


def _data_inventory(path: Path | None) -> dict:
    if path is None:
        return {}
    if path.is_dir():
        entries = list(islice(path.iterdir(), 13))
        return {
            "entries": [entry.name + ("/" if entry.is_dir() else "") for entry in entries[:12]],
            "scan_truncated": len(entries) > 12,
        }
    result = {"entries": [path.name]}
    if path.suffix.casefold() not in {".csv", ".tsv"}:
        return result
    try:
        with path.open("rb") as stream:
            sample = stream.read(64 * 1024)
        lines = sample.decode("utf-8-sig", errors="replace").splitlines(keepends=True)
        header = next(csv.reader(lines, delimiter="\t" if path.suffix.casefold() == ".tsv" else ","), [])
    except (OSError, csv.Error):
        return result
    if header:
        result["columns"] = header[:40]
    return result


def _code_inventory(path: Path | None) -> dict:
    if path is None:
        return {}
    if path.is_dir():
        entries = islice(path.iterdir(), 101)
        return {"python_candidates": [entry.name for entry in entries if entry.suffix in {".py", ".ipynb"}][:12]}
    result = {"python_candidates": [path.name]}
    if path.suffix.casefold() != ".py":
        return result
    try:
        with path.open("rb") as stream:
            source = stream.read(128 * 1024 + 1)
        if len(source) <= 128 * 1024:
            tree = ast.parse(source)
            result["symbols"] = [
                node.name for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ][:20]
    except (OSError, SyntaxError, ValueError):
        pass
    return result


def build_first_plan(values: dict[str, str]) -> dict:
    if not values["title"] or not values["goal"]:
        raise ValueError("실험 이름과 목표를 입력하세요.")
    kind = values["data_type"]
    if kind not in DATA_TYPES:
        raise ValueError("데이터 유형을 선택하세요.")
    task = values["task_type"]
    if task and task not in TASK_TYPES:
        raise ValueError("과제 유형을 확인하세요.")
    from .evaluation_settings import policy
    policy(values)
    data_path = _local_path(values["data_path"], "데이터 경로")
    code_path = _local_path(values["code_path"], "파이프라인 경로")
    checks = {
        "task_type": "분류, 수치 예측 등 과제 유형을 정해 주세요.",
        "success_criteria": "이번 실험의 성공 기준을 적어 주세요.",
        "metric": "주 평가 지표를 정해 주세요.",
        "direction": "평가 지표의 개선 방향을 선택해 주세요.",
        "data_description": "데이터가 무엇을 담고 있는지 설명해 주세요.",
        "sample_unit": "모델이 한 번에 처리하는 샘플의 단위를 적어 주세요.",
        "label": "예측 대상과 정답을 확인하는 방법을 적어 주세요.",
        "split": "학습과 검증에 사용할 데이터를 나누는 기준을 적어 주세요.",
    }
    if kind == "image":
        checks["grouping"] = "같은 개체나 촬영 세션의 이미지를 묶는 기준이나 해당 없음의 이유를 적어 주세요."
    elif kind == "audio":
        checks["grouping"] = "같은 화자나 녹음 세션의 클립을 묶는 기준이나 해당 없음의 이유를 적어 주세요."
    if code_path:
        checks["code_reference"] = "기준으로 삼을 코드의 진입점과 전처리·모델·평가 설정을 적어 주세요."
    pending = [message for name, message in checks.items() if not values[name]]
    if values["direction"] and values["direction"] not in {"minimize", "maximize"}:
        raise ValueError("평가 지표의 개선 방향을 확인하세요.")
    if code_path:
        baseline = "제공한 파이프라인에서 사용자가 지정한 설정과 검증 분할로 기준 결과를 재현한다."
    else:
        baseline = {
            ("table", "classification"): "고정 검증 분할에서 학습 구간의 최빈 클래스를 예측하는 기준을 평가한다.",
            ("table", "regression"): "학습 구간의 중앙값 예측을 기준으로 평가한다. 시계열이면 이전 기간 값 예측도 검토한다.",
            ("image", "classification"): "이미지와 라벨을 연결한 뒤, 이미지 특징 추출기와 단순 분류기로 기준 점수를 만든다.",
            ("audio", "classification"): "클립과 라벨을 연결한 뒤, 로그 멜 스펙트로그램 특징과 단순 분류기로 기준 점수를 만든다.",
        }.get((kind, task), "샘플과 정답을 읽는 방법을 정하고, 고정된 검증 분할에서 평가할 기준 모델을 선정한다.")
    return {
        "schema_version": 1,
        "trial_id": FIRST_TRIAL,
        "plan_type": "baseline",
        "plan_title": "기준 회차 계획",
        "registration": {name: values[name] for name in FIELDS if name not in {"data_path", "code_path"}},
        "baseline": baseline,
        "data_inventory": _data_inventory(data_path),
        "code_inventory": _code_inventory(code_path),
        "pending": pending,
    }


def load_registration(experiment_id: str) -> dict | None:
    if not IDENTIFIER.fullmatch(experiment_id):
        return None
    path = trial_dir(experiment_id, FIRST_TRIAL) / PLAN_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save_registration(values: dict[str, str], plan: dict, *, confirm: bool, experiment_id: str = "") -> str:
    if confirm and plan["pending"]:
        raise ValueError("확인할 항목을 채운 뒤 계획을 확정해 주세요.")
    if experiment_id:
        existing = load_registration(experiment_id)
        if existing is None or existing["status"] != "draft":
            raise ValueError("수정할 초안을 찾을 수 없습니다.")
    else:
        experiment_id = f"personal-{uuid4().hex}"
        competition_dir(experiment_id).mkdir(parents=True, exist_ok=False)
    _persist_registration(experiment_id, values, {**plan, "experiment_id": experiment_id,
                                                "status": "planned" if confirm else "draft"})
    return experiment_id


def _persist_registration(experiment_id: str, values: dict[str, str], plan: dict) -> None:
    save_state(experiment_id, {"competition": {
        "name": experiment_id,
        "platform": PERSONAL_PLATFORM,
        "topic": values["title"] or "작성 중인 개인 실험",
        "metric": values["metric"] or None,
        "objective": values["direction"] or None,
    }})
    save_json_atomic(
        competition_dir(experiment_id) / "personal_sources.json",
        {name: values[name] for name in ("data_path", "code_path")},
    )
    save_json_atomic(
        trial_dir(experiment_id, FIRST_TRIAL) / PLAN_FILE,
        plan,
    )
    write_first_plan_document(experiment_id)


def write_first_plan_document(experiment_id: str) -> Path | None:
    """Expose the registered baseline before execution; never replace an agent plan."""
    plan = load_registration(experiment_id)
    if not plan or plan.get('status') != 'planned':
        return None
    out_dir = trial_dir(experiment_id, FIRST_TRIAL)
    if any((out_dir / name).exists() for name in (
        'demo_experiment_plan.json', 'next_experiment.json', 'workspace_run.json', 'metrics.json',
    )) or next_settings_trial(experiment_id)[0] != FIRST_TRIAL:
        return None
    context = settings_for_planner(experiment_id, FIRST_TRIAL)
    settings = context['settings']
    runtime = context.get('prepared_data', {})
    direction = '높을수록 좋음' if settings['direction'] == 'maximize' else '낮을수록 좋음'
    lines = [
        f'# 1회차 사전 계획서 · {settings["title"]}', '',
        '등록 내용과 첨부 데이터에 근거한 실행 전 계획입니다. 아직 학습하거나 점수를 측정하지 않았습니다.',
        '에이전트가 실행을 준비할 때 세부 구현·학습 설정을 확정하며, 해당 계획서로 갱신됩니다.', '',
        f'- 실험 ID: `{experiment_id}`', f'- 회차: `{FIRST_TRIAL}`',
        f'- 설정 버전: {context["settings_revision"]}', '',
        '## 목표와 첫 모델', '', settings['goal'], '',
        '## 성공 기준과 평가', '', settings['success_criteria'], '',
        f'- 주 평가 지표: {runtime.get("metric") or settings["metric"]} ({direction})',
        '- 첫 회차의 결과를 기준으로 기록하고, 다음 회차에서 변경 요소와 결과 차이를 비교합니다.',
        '- 제출 파일이나 리더보드 없이 로컬 검증 결과로 회차를 완료합니다.', '',
        '## 데이터와 입력 구성', '', settings['data_description'], '',
        f'- 샘플 단위: {settings["sample_unit"]}', f'- 정답: {settings["label"]}', '',
        '### 첨부 데이터와 설명', '',
    ]
    for dataset in context['datasets']:
        lines.extend([f'- {dataset["name"]}: {dataset["description"]}',
                      f'  - 경로: `{dataset["local_path"]}`'])
    sources = draft_values(experiment_id, plan)
    if sources.get('data_path'):
        lines.append(f'- 등록 데이터 경로: `{sources["data_path"]}`')
    if not context['datasets'] and not sources.get('data_path'):
        lines.append('- 학습 데이터를 첨부한 뒤 실행 준비가 필요합니다.')
    lines.extend(['', '## 학습·검증 분할과 비교 조건', '', settings['split'], '', settings.get('grouping', '')])
    if runtime:
        lines.extend(['', '### 실행 준비에서 확인한 데이터', '',
                      f'- 사용 파일: {runtime["file_count"]}개',
                      f'- 입력 특성: {len(runtime["feature_columns"])}개'])
        if runtime.get('train_groups') is not None:
            lines.extend([f'- 학습 그룹: {runtime["train_groups"]}개 / 검증 그룹: {runtime["validation_groups"]}개',
                          f'- 학습 클래스별 샘플 수: {runtime["train_class_counts"]}',
                          f'- 검증 클래스별 샘플 수: {runtime["validation_class_counts"]}'])
        for skipped in runtime.get('skipped', []):
            reason = {'missing_target': '정답 컬럼 없음', 'insufficient_rows': '샘플 구성에 필요한 행 부족'}.get(skipped['reason'], skipped['reason'])
            lines.append(f'- 제외한 파일: `{skipped["file"]}` ({reason})')
    lines.extend(['', '## 참고 코드', '', settings.get('code_reference') or sources.get('code_path') or '등록된 참고 코드 없음', '',
                  '## 실행 순서', '',
                  '1. 등록한 목표·데이터 설명과 참고 코드를 읽고 첫 모델의 세부 실행 계획을 확정합니다.',
                  '2. 지정한 분할에서 학습하고 로컬 검증 지표를 기록합니다.',
                  '3. 결과와 오류를 보존하고 다음 회차의 변경 요소·비교 조건을 계획합니다.', ''])
    path = out_dir / 'user_view' / '01_plan.ko.md'
    write_text(path, '\n'.join(lines))
    return path


def save_input_draft(experiment_id: str, values: dict[str, str], revision: int) -> dict:
    if not IDENTIFIER.fullmatch(experiment_id) or revision < 1:
        raise ValueError("초안 식별자를 확인해 주세요.")
    existing = load_registration(experiment_id)
    if existing and existing["status"] != "draft":
        raise ValueError("확정한 실험은 설정 편집에서 수정하세요.")
    if existing and revision <= existing.get("input_revision", 0):
        stored = draft_values(experiment_id, existing)
        if all(stored.get(name, "") == values[name] for name in FIELDS):
            return existing
        raise ValueError("다른 창에서 초안이 변경되었습니다. 입력 내용을 복사한 뒤 실험 목록에서 최신 초안을 확인하세요.")
    plan = {
        "schema_version": 1, "experiment_id": experiment_id, "trial_id": FIRST_TRIAL,
        "status": "draft", "plan_type": "baseline", "plan_title": "작성 중인 첫 계획",
        "registration": {name: values[name] for name in FIELDS if name not in {"data_path", "code_path"}},
        "baseline": "입력 내용을 저장했습니다. 첫 계획서 확인을 눌러 계획을 검토하세요.",
        "pending": [], "data_inventory": {}, "code_inventory": {}, "input_revision": revision,
        "updated_at": now_iso(),
    }
    _persist_registration(experiment_id, values, plan)
    return plan


def draft_values(experiment_id: str, plan: dict) -> dict[str, str]:
    sources_path = competition_dir(experiment_id) / "personal_sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    return {**plan["registration"], **sources, "_input_revision": str(plan.get("input_revision", 0))}


def dataset_registry(experiment_id: str) -> dict:
    if not IDENTIFIER.fullmatch(experiment_id):
        raise ValueError("개인 실험을 확인해 주세요.")
    path = competition_dir(experiment_id) / "personal_datasets.json"
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        registry = {'schema_version': 1, 'datasets': [], 'events': [], 'revision': 0}
    sources = load_json(competition_dir(experiment_id) / 'personal_sources.json')
    primary = sources.get('data_path')
    if primary:
        primary = str(Path(primary.strip('"')).expanduser().resolve())
    if primary and not any(item['local_path'] == primary for item in registry['datasets']):
        registration = load_registration(experiment_id)
        registry['datasets'].insert(0, {'id':'registration-data', 'name':'최초 등록 데이터', 'local_path':primary,
            'description':registration['registration']['data_description'], 'scope':'baseline', 'target_trial_id':FIRST_TRIAL,
            'inventory':registration.get('data_inventory', {})})
    return registry


def load_datasets(experiment_id: str, *, trial_id=None) -> list[dict]:
    registry = dataset_registry(experiment_id)
    target = int((trial_id or next_settings_trial(experiment_id)[0]).split('_')[1])
    excluded = {item['dataset_id'] for item in registry.get('events', [])
                if int(item['target_trial_id'].split('_')[1]) <= target}
    return [item for item in registry['datasets'] if item['id'] not in excluded
            and int(item.get('target_trial_id', FIRST_TRIAL).split('_')[1]) <= target]


def edit_dataset(experiment_id: str, form: dict[str, list[str]]) -> None:
    registry = dataset_registry(experiment_id)
    if form.get('data_revision') != [str(registry.get('revision', 0))]:
        raise ValueError('다른 데이터 변경이 저장됐습니다. 최신 목록을 확인하고 다시 수정하세요.')
    dataset_id = (form.get('dataset_id') or [''])[0]
    item = next((item for item in load_datasets(experiment_id) if item['id'] == dataset_id), None)
    if item is None:
        raise ValueError('변경할 활성 데이터를 찾을 수 없습니다.')
    action = (form.get('dataset_action') or [''])[0]
    if action not in {'update', 'exclude'}:
        raise ValueError('데이터 변경 동작을 확인하세요.')
    target = next_settings_trial(experiment_id)[0]
    if action == 'update':
        values = dataset_values(form)
        path = _local_path(values['path'], '데이터 경로')
        if not values['name'] or not values['description'] or path is None:
            raise ValueError('데이터 이름·경로·설명을 입력하세요.')
        registry['datasets'].append({**item, 'id':uuid4().hex, 'name':values['name'], 'local_path':str(path),
            'description':values['description'], 'target_trial_id':target, 'added_at':now_iso(),
            'inventory':_data_inventory(path), 'replaces_id':dataset_id})
    registry.setdefault('events', []).append({'action':action, 'dataset_id':dataset_id,
                                             'target_trial_id':target, 'created_at':now_iso()})
    registry['revision'] = registry.get('revision', 0) + 1
    save_json_atomic(competition_dir(experiment_id) / 'personal_datasets.json', registry)
    write_first_plan_document(experiment_id)


def dataset_values(form: dict[str, list[str]]) -> dict[str, str]:
    return {name: (form.get(name) or [""])[0].strip()
            for name in ("name", "path", "description", "scope")}


def add_dataset(experiment_id: str, values: dict[str, str]) -> None:
    if load_registration(experiment_id) is None:
        raise ValueError("등록된 개인 실험을 찾을 수 없습니다.")
    name, description, scope = (values[key] for key in ("name", "description", "scope"))
    if not name or not description or scope not in DATASET_SCOPES:
        raise ValueError("데이터 이름, 설명, 적용할 회차를 입력하세요.")
    path = _local_path(values["path"], "추가 데이터 경로")
    if path is None:
        raise ValueError("추가할 파일 또는 폴더 경로를 입력하세요.")
    if scope == "baseline" and not can_add_baseline_input(experiment_id):
        raise ValueError("이미 시작한 기준 회차의 입력은 보존됩니다. 후속 회차에 데이터를 추가하세요.")
    registry = dataset_registry(experiment_id)
    datasets = load_datasets(experiment_id)
    record = {"name": name, "description": description, "scope": scope, "local_path": str(path)}
    if any(all(dataset[key] == value for key, value in record.items()) for dataset in datasets):
        return
    registry['datasets'].append({**record, "id": uuid4().hex, "added_at": now_iso(), "inventory": _data_inventory(path),
                     "target_trial_id": next_settings_trial(experiment_id)[0]})
    registry['revision'] = registry.get('revision', 0) + 1
    save_json_atomic(competition_dir(experiment_id) / "personal_datasets.json", registry)
    write_first_plan_document(experiment_id)


def can_add_baseline_input(experiment_id: str) -> bool:
    return next_settings_trial(experiment_id)[0] == FIRST_TRIAL


def next_settings_trial(experiment_id: str) -> tuple[str, str | None]:
    trials = [trial for trial in list_trials(experiment_id) if re.fullmatch(r"trial_\d+", trial["trial_id"])]
    trials.sort(key=lambda trial: int(trial["trial_id"].split("_")[1]))
    started = [trial["trial_id"] for trial in trials if trial["status"] not in UNSTARTED_TRIAL_STATUSES]
    completed = [trial["trial_id"] for trial in trials if trial["status"] == "completed"]
    from .paths import experiment_dir
    from .trial_artifacts import read_trial_json
    for path in experiment_dir(experiment_id).glob('trial_*/internal/personal_runtime_context.json'):
        folder=path.parent.parent
        if (folder.name=='trial_001' or read_trial_json(folder,'demo_experiment_plan.json').get('status')=='ready'
                or read_trial_json(folder,'workspace_run.json') or (folder/'internal/execution_observation.json').is_file()):
            started.append(folder.name)
    loop = load_json(loop_state_path())
    if loop.get("competition") == experiment_id and loop.get("status") in {"starting", "running", "resuming"}:
        active = str(loop.get("current_trial") or "")
        if re.fullmatch(r"trial_\d+", active):
            started.append(active)
    latest_started = max(started, key=lambda trial: int(trial.split("_")[1]), default=None)
    return (next_trial_id(latest_started) if latest_started else FIRST_TRIAL, completed[-1] if completed else None)


def load_settings_history(experiment_id: str, first_plan: dict) -> list[dict]:
    if not IDENTIFIER.fullmatch(experiment_id):
        raise ValueError("개인 실험을 확인해 주세요.")
    original = {"revision": 0, "settings": first_plan["registration"], "note": "", "changes": []}
    path = competition_dir(experiment_id) / "personal_settings.json"
    try:
        revisions = json.loads(path.read_text(encoding="utf-8"))["revisions"]
    except FileNotFoundError:
        revisions = []
    return [original, *revisions]


def save_settings_revision(experiment_id: str, form: dict[str, list[str]]) -> None:
    first_plan = load_registration(experiment_id)
    if first_plan is None or first_plan["status"] != "planned":
        raise ValueError("등록을 확정한 개인 실험에서 설정을 변경할 수 있습니다.")
    history = load_settings_history(experiment_id, first_plan)
    current = history[-1]
    if form.get("expected_revision") != [str(current["revision"])]:
        raise ValueError("다른 변경이 이미 저장되었습니다. 현재 설정을 확인한 뒤 다시 편집하세요.")
    target, source = next_settings_trial(experiment_id)
    previous = current["settings"]
    previous_note = current["note"] if current.get("target_trial_id") == target else ""
    restore = (form.get("restore_revision") or [""])[0]
    if restore:
        restored = next((item for item in history[:-1] if str(item["revision"]) == restore), None)
        if restored is None:
            raise ValueError("복원할 설정 버전을 찾을 수 없습니다.")
        settings = restored["settings"]
        note = f"설정 버전 {restore}을 복원한다."
    else:
        settings = dict(previous)
        for key in EDITABLE_SETTINGS.keys() & form.keys():
            settings[key] = form[key][0].strip()
        note = (form.get("note") or [previous_note])[0].strip()
        required = set(EDITABLE_SETTINGS) - {"grouping", "code_reference", *EXTRA_FIELDS}
        if settings["data_type"] in {"image", "audio"}:
            required.add("grouping")
        if draft_values(experiment_id, first_plan).get("code_path"):
            required.add("code_reference")
        missing = [label for key, label in EDITABLE_SETTINGS.items() if key in required and not settings.get(key)]
        if missing:
            raise ValueError("입력할 항목: " + ", ".join(missing))
        if settings["direction"] not in {"minimize", "maximize"}:
            raise ValueError("평가 지표의 개선 방향을 확인하세요.")
    from .evaluation_settings import policy
    policy(settings)  # Validate optional metric directions before persisting.
    changes = [
        {"field": key, "before": previous.get(key, ""), "after": settings.get(key, "")}
        for key in EDITABLE_SETTINGS if previous.get(key, "") != settings.get(key, "")
    ]
    if not changes and note == previous_note and not restore:
        return
    revision = {
        "revision": current["revision"] + 1, "settings": settings, "note": note, "changes": changes,
        "target_trial_id": target, "source_trial_id": source, "created_at": now_iso(),
    }
    save_json_atomic(competition_dir(experiment_id) / "personal_settings.json", {
        "schema_version": 1, "revisions": [*history[1:], revision],
    })
    write_first_plan_document(experiment_id)


def build_settings_plan(history: list[dict], target_trial_id: str) -> dict | None:
    revisions = [item for item in history if item.get("target_trial_id") == target_trial_id]
    if not revisions:
        return None
    first_index = history.index(revisions[0])
    baseline = history[first_index - 1]["settings"]
    latest = revisions[-1]
    settings = latest["settings"]
    changes = [
        {"field": key, "before": baseline.get(key, ""), "after": settings.get(key, "")}
        for key in EDITABLE_SETTINGS if baseline.get(key, "") != settings.get(key, "")
    ]
    return {
        "status": "draft", "target_trial_id": target_trial_id, "source_trial_id": latest["source_trial_id"],
        "settings_revision": latest["revision"], "settings": settings, "changes": changes,
        "note": latest["note"],
        "evaluation_changed": any(change["field"] in {"metric", "direction", "split", "sample_unit", "label", "grouping"}
                                  for change in changes),
    }


def settings_for_planner(experiment_id: str, trial_id: str) -> dict | None:
    if not re.fullmatch(r"trial_\d+", trial_id):
        return None
    first_plan = load_registration(experiment_id)
    if not first_plan or first_plan["status"] != "planned":
        return None
    from .personal_trial_context import frozen_context, digest
    frozen = frozen_context(experiment_id, trial_id)
    if frozen:
        from copy import deepcopy
        return deepcopy(frozen['planner_context'])
    history = load_settings_history(experiment_id, first_plan)
    applicable = [history[0], *(item for item in history[1:]
                                if int(item["target_trial_id"].split("_")[1]) <= int(trial_id.split("_")[1]))]
    current = applicable[-1]
    result = build_settings_plan(applicable, trial_id) or {
        "settings_revision": current["revision"], "settings": current["settings"], "changes": [], "note": "",
    }
    result["datasets"] = [item for item in load_datasets(experiment_id, trial_id=trial_id)
                          if int(item.get('target_trial_id', FIRST_TRIAL).split('_')[1]) <= int(trial_id.split('_')[1])]
    runtime = load_json(competition_dir(experiment_id) / 'personal_runtime.json')
    if runtime:
        result['prepared_data'] = runtime
    result['input_revision'] = digest(result)
    return result


def build_dataset_followup_plan(first_plan: dict, datasets: list[dict], *, settings: dict | None = None,
                                comparison_trial_id: str | None = None) -> dict | None:
    additions = [dataset for dataset in datasets if dataset["scope"] == "followup"]
    if not additions:
        return None
    registration = settings or first_plan["registration"]
    return {
        "status": "draft",
        "comparison_trial_id": comparison_trial_id or first_plan["trial_id"],
        "metric": registration["metric"],
        "direction": registration["direction"],
        "split": registration["split"],
        "grouping": registration["grouping"],
        "baseline_dataset_ids": [dataset["id"] for dataset in datasets if dataset["scope"] == "baseline"],
        "changes": [{
            "dataset_id": item["id"],
            "name": item["name"],
            "description": item["description"],
            "hypothesis": f'{item["name"]} 데이터를 설명에 적힌 방식으로 연결했을 때 기준 회차 대비 평가 지표가 개선되는지 확인한다.',
        } for item in additions],
    }
