"""Read-only, evidence-backed short descriptions for local trial lists."""
import math
import re

from .code_writer_evidence import collect_trial, _read
from .execution_facts import resolve_trial_plan
from .paths import trial_dir
from .trial_base import load_code_base_contract


AXIS_LABELS = {
    'model_family': '모델 변경', 'model_hyperparameters': '학습 설정 조정',
    'hyperparameter_tuning': '학습 설정 조정', 'preprocessing': '전처리 변경',
    'feature_engineering': '입력 특성 변경', 'feature_representation': '입력 특성 변경',
    'data_loading': '데이터 구성 변경', 'loss_objective': '손실 함수 변경',
    'execution_environment': '실행 환경 변경', 'scoring_logic': '평가 방식 변경',
    'validation': '검증 방식 변경', 'training': '학습 방식 변경',
}
PARAMETERS = {
    'learning_rate': ('학습률', ('learning_rate', 'lr')),
    'weight_decay': ('가중치 감쇠', ('weight_decay',)),
    'dropout': ('드롭아웃', ('dropout', 'dropout_probability')),
    'label_smoothing': ('라벨 스무딩', ('label_smoothing',)),
    'batch_size': ('배치 크기', ('batch_size',)), 'epochs': ('에포크', ('epochs',)),
    'max_depth': ('최대 깊이', ('max_depth',)), 'n_estimators': ('트리 수', ('n_estimators',)),
    'num_layers': ('레이어 수', ('num_layers',)), 'hidden_dim': ('은닉 차원', ('hidden_dim',)),
    'window_size': ('윈도우 크기', ('window_size',)), 'stride': ('stride', ('stride',)),
}


def parameter_for_axis(axis):
    for key, item in PARAMETERS.items():
        if key in axis or (key == 'epochs' and 'epoch' in axis):
            return key, item
    return None


def brief_change(summary):
    axis = summary['axis_id']
    parameter = parameter_for_axis(axis)
    if parameter:
        text = parameter[1][0] + ' 조정'
    elif 'median' in axis:
        text = '중앙값 필터 조정'
    elif 'relative_coordinate' in axis:
        text = '상대 좌표 적용'
    elif 'normalization' in axis or 'standardization' in axis:
        text = '정규화 방식 변경'
    elif 'model_family' in axis:
        text = '모델 교체'
    elif 'execution_environment' in axis:
        text = '실행 장치 변경'
    else:
        text = summary['axis']
    prefix = '' if summary['observed'] else ('계획 · ' if summary['execution_status'] not in {'completed', 'legacy_measured'} else '미확인 · ')
    return prefix + _short(text, 24)


def _short(value, limit=150):
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _value(value):
    if isinstance(value, float):
        return format(value, '.6g') if math.isfinite(value) else '미측정'
    return _short(value, 60)


def _setting(record, names):
    for name in names:
        value = record['actual'].get('settings', {}).get(name)
        if value is not None:
            return value
    return None


def _model(record):
    return record['actual'].get('model', {}).get('class_name')


def _task_key(task):
    # Task IDs include an attempt prefix and an invocation suffix. Task names
    # are the portable semantic identity across different trial attempts.
    return str(task.get('name') or task.get('task_name') or '')


def _new_work(current, base):
    if not base.get('tasks'):
        return None
    previous = {_task_key(task) for task in base['tasks'] if task.get('status') == 'completed'}
    for task in current['tasks']:
        observed = task.get('observed') or {}
        name = _task_key(task)
        if (task.get('status') == 'completed' and name and name not in previous
                and observed.get('role') != 'training'
                and (observed.get('trial_change') or observed.get('role') == 'preprocessing')):
            return _short(name)
    return None


class TrialChangeSummaries:
    """Cache only within one render; a later refresh reads the latest records."""
    def __init__(self, competition):
        self.competition = competition
        self.records = {}

    def _record(self, trial):
        if trial in self.records:
            return self.records[trial]
        folder = trial_dir(self.competition, trial)
        plan = resolve_trial_plan(self.competition, trial)
        contract = load_code_base_contract(self.competition, trial)
        if 'code_base_trial_id' in contract:
            base = contract['code_base_trial_id']
        elif 'code_base_trial_id' in plan:
            base = plan['code_base_trial_id']
        else:
            base = plan.get('source_trial_id')
        observation = _read(folder / 'internal/execution_observation.json')
        record = {'plan': plan, 'base': base, 'actual': collect_trial(self.competition, trial),
                  'tasks': observation.get('tasks') or []}
        self.records[trial] = record
        return record

    def get(self, trial):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.competition) or not re.fullmatch(r'trial_\d+', trial):
            return None
        current = self._record(trial)
        plan = current['plan']
        axis = str(plan.get('primary_change_axis') or '')
        category = axis.partition(':')[0]
        label = AXIS_LABELS.get(category, _short(axis.replace('_', ' '), 45) or '기준 모델 구축')
        base_id = current['base']
        valid_base = bool(isinstance(base_id, str) and re.fullmatch(r'trial_\d+', base_id)
                          and int(base_id[6:]) < int(trial[6:]))
        base = self._record(base_id) if valid_base else {'actual': {}, 'tasks': []}
        status = current['actual']['execution_status']
        finished = status in {'completed', 'legacy_measured'}
        detail = None
        if finished:
            for key, (name, aliases) in PARAMETERS.items():
                selected = parameter_for_axis(axis)
                if not selected or key != selected[0]:
                    continue
                after, before = _setting(current, aliases), _setting(base, aliases)
                if after is not None:
                    if before is not None and before != after:
                        detail = f'{name} {_value(before)} → {_value(after)}'
                    elif before is not None:
                        detail = f'{name} {_value(after)} · 기준과 동일'
                    else:
                        detail = f'{name} {_value(after)} · 기준값 미확인'
                    break
            if not detail and category == 'model_family':
                before, after = _model(base), _model(current)
                if before and after and before != after:
                    detail = f'{before} → {after}'
                elif after:
                    detail = f'실행 모델: {after} · 구조 변경은 상세 확인'
            if not detail and category == 'execution_environment':
                before = _setting(base, ('actual_device',)) or base['actual'].get('model', {}).get('device')
                after = _setting(current, ('actual_device',)) or current['actual'].get('model', {}).get('device')
                if after:
                    detail = f'실행 장치: {before} → {after}' if before and before != after else f'실행 장치: {after}'
            if not detail:
                detail = _new_work(current, base)
            if not detail and not valid_base and _model(current):
                detail = f'{_model(current)} 기준 결과 생성'
        observed = bool(detail)
        if not detail:
            candidate = plan.get('candidate') if isinstance(plan.get('candidate'), dict) else {}
            details = plan.get('change_details') or []
            if isinstance(details, str):
                details = [details]
            if not isinstance(details, list):
                details = []
            text = candidate.get('description') or candidate.get('name') or (details[0] if details else None) or plan.get('plan_title')
            if text:
                prefix = '계획 · 적용 미확인: ' if finished else '계획: '
                detail = prefix + _short(text, 120)
            else:
                detail = '변경 내용 기록 없음' if finished else '변경 계획 대기'
        result = {'axis': label, 'axis_id': axis, 'detail': _short(detail),
                  'code_base_trial_id': base_id if valid_base else None,
                  'observed': observed, 'execution_status': status}
        result['brief'] = brief_change(result)
        return result


def decorate_trial_changes(soup, competition):
    """Reuse the formerly hidden axis column; leave DOM column indices intact."""
    summaries = TrialChangeSummaries(competition)
    for table in soup.select('.trial-table'):
        table['data-change-summaries'] = '1'
        header = table.select_one('thead tr')
        if header:
            cells = header.find_all('th', recursive=False)
            if len(cells) >= 12:
                cells[3].string = '코드 기준'
                cells[6].string = '변경 내용'
                cells[6]['class'] = list(dict.fromkeys([*cells[6].get('class', []), 'trial-change-summary']))
        for row in table.select('tbody tr'):
            cells = row.find_all('td', recursive=False)
            if len(cells) < 12:
                continue
            trial = cells[0].get_text(strip=True)
            try:
                summary = summaries.get(trial)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                # A damaged history entry must not take down the dashboard.
                summary = {'axis': '기록 확인 필요', 'axis_id': '',
                           'detail': '변경 내용 기록을 읽지 못했습니다.', 'observed': False,
                           'code_base_trial_id': cells[3].get_text(strip=True)}
            if not summary:
                continue
            cell = cells[6]
            cell.clear()
            cell['class'] = list(dict.fromkeys([*cell.get('class', []), 'trial-change-summary']))
            cell['data-change-observed'] = str(summary['observed']).lower()
            cell['title'] = summary['axis_id'] + '\n' + summary['detail']
            for tag, class_name, value in [('strong', 'trial-change-axis', summary['axis']),
                                           ('span', 'trial-change-detail', summary.get('brief', '기록 확인 필요'))]:
                node = soup.new_tag(tag, attrs={'class': class_name})
                node.string = value
                cell.append(node)
            cells[3].string = summary['code_base_trial_id'] or '-'
    for card in soup.select('[data-mobile-trial-row]'):
        try:
            summary = summaries.get(card['data-mobile-trial-row'])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        if not summary:
            continue
        existing = card.select_one('.trial-change-mobile')
        if existing:
            existing.decompose()
        note = soup.new_tag('p', attrs={'class': 'trial-change-mobile'})
        note.string = summary['axis'] + ' · ' + summary['brief']
        card.append(note)
        base_label = card.select_one('header > span')
        if base_label:
            base_label.string = '코드 기준 ' + (summary['code_base_trial_id'] or '-')
