"""Read-only start/resume suggestions for the local literature dialog."""
import json

from .cli_app import load_json
from .paper_review_bridge import _fingerprint
from . import paper_proposal as proposals


def records(competition):
    directory = proposals.proposal_path(competition, 'LP-' + '0'*24).parent
    result = []
    for path in sorted(directory.glob('LP-*.json'), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        row = load_json(path)
        if isinstance(row, dict) and row.get('competition') == competition and row.get('origin') in {'researcher','agent',None}:
            result.append(row)
    return result


def context_key(brief):
    # Previous searches grow as soon as a request is registered; they must not
    # invalidate that same request. Actual settings/results/code do invalidate it.
    if brief.get('context_identity'):return brief['context_identity']
    return _fingerprint({k: brief.get(k) for k in (
        'latest_settings', 'baseline', 'history', 'baseline_code_excerpt', 'settings_revision', 'input_revision')})


def history_anchor(competition):
    """A new follow-up has its own identity; duplicate clicks still deduplicate."""
    for row in records(competition):
        if row.get('research_hold') or row.get('status') in {
                'completed', 'completed_reused', 'skipped', 'held', 'rejected',
                'no_sources', 'no_transfer', 'needs_recheck', 'failed'}:
            return row['id']
    return None


def current_record(competition, row, brief):
    from .paper_request_editor import target_trial
    if row.get('planning_trial') != target_trial(competition) or row.get('baseline') != brief['baseline']:
        return False
    try:
        proposals._reader(row)(row['declared']['experiment_id'])
        if row.get('mode')=='manual' and not row.get('search_context_key'):return True
        if row.get('search_context_key'):
            return row['search_context_key'] == context_key(brief)
        # Compatibility with saved requests from before the entry redesign.
        observation = next(x for x in row['declared'].get('observations', []) if x.get('id') == 'O-search-context')
        previous = json.loads(observation['statement'])
        return all(previous.get(k) == brief.get(k) for k in ('latest_settings', 'baseline', 'history'))
    except (ValueError, OSError, KeyError, TypeError, StopIteration):
        return False


def offer(competition, prepared=None):
    from .paper_search_context import build
    try:
        prepared = prepared or build(competition, '')
    except (ValueError, OSError, KeyError, TypeError) as error:
        return {'ready': False, 'message': str(error)}
    brief = prepared['brief']
    result = {'ready': True, 'direction': brief['suggested_direction'], 'baseline': prepared['baseline']}
    prior = records(competition)
    if not prior:
        return result
    row = prior[0]
    if row.get('research_hold') or row.get('selection'):
        return result
    from .paper_run_status import health
    state=health(row)
    actions = {'proposed': ('prepare', '이어서 검색'), 'paused': ('continue', '이어서 검색'),
               'needs_input': ('resume', '입력 조건 확인 후 재개'),
               'needs_budget': ('resume', '예산 확인 후 재개')}
    views = {'running': '진행 중인 검색 보기', 'awaiting_external_approval': '승인 대기 중인 검색 보기',
             'awaiting_review': '검색 결과 검토', 'needs_recovery': '중단 상태 확인'}
    status = row.get('status')
    if status not in actions and status not in views:
        return result
    if not current_record(competition, row, brief):
        result['notice'] = '실험 조건·기록 또는 입력 구성 방식이 바뀌었습니다. 이전 검색은 보존하고 최신 조건으로 새 검색을 준비했습니다.'
        return result
    action, label = actions.get(status, ('view', views.get(status)))
    if status in {'needs_input','needs_budget'} and not state['resumable']:
        action='view'
        label='입력 구성 수정 필요' if state['code']=='input_limit' else '중단 원인 확인'
    result.update(proposal=row['id'], action=action, label=label, status=status)
    if status == 'needs_budget':
        result['notice'] = '기존 예산 한도는 유지합니다. 예산 조건이 충족돼야 검색을 계속할 수 있습니다.'
    if status == 'needs_input':
        result['notice'] = '기록된 중단 사유와 입력 조건을 다시 확인합니다. 추가 정보가 필요하면 결과 화면에 안내합니다.'
    if status in views:
        result['notice'] = '승인이나 검토가 필요한 검색입니다. 저장된 상태를 먼저 확인해 주세요.'
    return result


def topic_id(text):
    import re
    value=str(text).strip().split('\n최신 목표:')[0]
    value=re.sub(r'^연구 방향:\s*','',value)
    return _fingerprint(' '.join(value.casefold().split()))
