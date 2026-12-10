"""Current public leaderboard positions for individual submitted trial scores."""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .execution_profile import load_execution_profile
from .integrations import kaggle_cli
from .paths import project_root, trial_dir
from .state_db import get_trial_summary
from .trial_artifacts import read_trial_json


CACHE_SECONDS = 300
RETRY_SECONDS = 60
_snapshot_lock = threading.Lock()


def _score(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def public_score_distribution(data: dict[str, Any], objective: str) -> list[str]:
    if data.get('scope') != 'public' or data.get('complete') is not True:
        raise ValueError('Complete public leaderboard required')
    teams: dict[str, Decimal] = {}
    for row in data.get('rows', []):
        score = _score(row.get('score'))
        team = row.get('team_id')
        if score is None:
            continue
        if not team or str(team) in teams:
            raise ValueError('Leaderboard team identity invalid')
        teams[str(team)] = score
    if not teams:
        raise ValueError('No scored leaderboard teams')
    return [str(value) for value in sorted(teams.values(), reverse=objective == 'maximize')]


def score_position(score: Any, scores: list[str], objective: str) -> dict[str, Any]:
    value = _score(score)
    if value is None or objective not in {'maximize', 'minimize'} or not scores:
        return {'status': 'unavailable', 'rank': None, 'total_teams': None, 'top_percent': None}
    values = [_score(item) for item in scores]
    if any(item is None for item in values):
        raise ValueError('Invalid cached leaderboard scores')
    better = sum(item > value if objective == 'maximize' else item < value for item in values)
    total = len(values)
    rank = better + 1
    if rank > total:
        return {'status': 'below_leaderboard', 'rank': None, 'total_teams': total, 'top_percent': None}
    return {'status': 'ready', 'rank': rank, 'total_teams': total,
            'top_percent': str(Decimal(rank) * 100 / Decimal(total)),
            'tied_teams': sum(item == value for item in values)}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def _recent(timestamp: Any, seconds: int) -> bool:
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds()
        return 0 <= age < seconds
    except (TypeError, ValueError):
        return False


def leaderboard_snapshot_path(competition: str) -> Path:
    return project_root() / 'runtime' / 'leaderboards' / competition / 'public_leaderboard_snapshot.json'


def _snapshot(competition: str, slug: str, objective: str, refresh: bool) -> dict[str, Any]:
    path = leaderboard_snapshot_path(competition)
    if not refresh:
        cached = _read(path)
        return cached if cached.get('slug') == slug else {}
    with _snapshot_lock:
        cached = _read(path)
        if cached.get('slug') != slug:
            cached = {}
        if _recent(cached.get('checked_at'), CACHE_SECONDS) or _recent(cached.get('last_attempt_at'), RETRY_SECONDS):
            return cached
        attempted = datetime.now(timezone.utc).isoformat()
        try:
            response = kaggle_cli.fetch_full_leaderboard(slug, project_root())
            if not response.get('ok'):
                raise ValueError('Leaderboard download unavailable')
            scores = public_score_distribution(response['leaderboard'], objective)
            cached = {'scope': 'public', 'slug': slug, 'checked_at': datetime.now(timezone.utc).isoformat(), 'scores': scores,
                      'total_teams': len(scores), 'last_attempt_at': attempted, 'refresh_failed': False}
        except (Exception, SystemExit):
            cached = {**cached, 'slug': slug, 'last_attempt_at': attempted, 'refresh_failed': True}
        _write(path, cached)
        return cached


def get_trial_ranking(competition: str, trial_id: str, *, refresh: bool = False,
                      db_path: Path | None = None) -> dict[str, Any]:
    if not re.fullmatch(r'[\w-]+', competition) or not re.fullmatch(r'trial_\d+', trial_id):
        raise ValueError('Invalid trial identifier')
    summary = get_trial_summary(competition, trial_id, db_path)
    if not summary:
        raise FileNotFoundError(trial_id)
    submission = read_trial_json(trial_dir(competition, trial_id), 'submission_run.json')
    score = summary.get('lb_score')
    duplicate_source = None
    if score is None and submission.get('status') == 'duplicate_submission':
        duplicate_source = submission.get('duplicate_of_trial_id')
        original = get_trial_summary(competition, str(duplicate_source), db_path) if duplicate_source else None
        score = (original or {}).get('lb_score')
    if score is None:
        return {'status': 'score_pending', 'rank': None, 'total_teams': None, 'top_percent': None}
    try:
        profile = load_execution_profile(competition)
    except (OSError, ValueError):
        profile = {}
    if profile.get('platform') != 'kaggle':
        return {'status': 'unsupported', 'rank': None, 'total_teams': None, 'top_percent': None}
    objective = summary.get('objective') or profile.get('objective')
    if objective not in {'maximize', 'minimize'}:
        return {'status': 'unavailable', 'rank': None, 'total_teams': None, 'top_percent': None}
    slug = submission.get('kaggle_competition_slug') or profile.get('kaggle_competition_slug') or competition
    if not re.fullmatch(r'[A-Za-z0-9_-]+', str(slug)):
        raise ValueError('Invalid Kaggle slug')
    snapshot = _snapshot(competition, slug, objective, refresh)
    result = {**score_position(score, snapshot.get('scores', []), objective),
              'checked_at': snapshot.get('checked_at'), 'refresh_failed': snapshot.get('refresh_failed', False),
              'scope': 'public', 'rank_basis': 'submitted_score', 'duplicate_source': duplicate_source}
    if refresh and result['status'] == 'ready':
        _write(trial_dir(competition, trial_id) / 'internal' / 'leaderboard_rank.json', result)
    return result


def ranking_display(result: dict[str, Any]) -> dict[str, str]:
    rank, total = result.get('rank'), result.get('total_teams')
    position = f'{rank:,}위 / {total:,}팀' if rank and total else f'최하위권 / {total:,}팀' if result.get('status') == 'below_leaderboard' and total else '조회되지 않음'
    percent = _score(result.get('top_percent'))
    percentile = ('상위 <0.01%' if percent < Decimal('0.01') else f'상위 {percent:.2f}%') if percent is not None else '조회되지 않음'
    note = '공개 리더보드 제출 팀 기준 · 각 회차 점수로 추정 · 동점은 동일 순위'
    if result.get('status') == 'score_pending':
        note = '제출 점수가 확인되면 순위를 조회합니다.'
    elif result.get('status') == 'unsupported':
        note = '이 플랫폼의 전체 리더보드 조회는 지원되지 않습니다.'
    elif result.get('refresh_failed'):
        note += ' · 최신 조회 실패'
    if result.get('duplicate_source'):
        note += f" · {result['duplicate_source']}의 동일 제출 점수 참조"
    return {'position': position, 'percentile': percentile, 'checked_at': result.get('checked_at') or '', 'note': note}
