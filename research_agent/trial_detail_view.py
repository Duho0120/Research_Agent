from __future__ import annotations

import math
import re
from html import escape
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime, timezone, timedelta
from typing import Any

from .paths import trial_dir
from .state_db import get_trial_summary
from .state_query import get_trial_detail
from .trial_artifacts import read_trial_json
from .trial_detail_record import trial_usage_rows, resolve_execution_info
from .trial_user_view_effective import _stage_name
from .user_insight_policy import user_insight_trial_records
from .token_cost_policy import PROVIDER_LABELS, estimate_trial_cost
from .trial_ranking import get_trial_ranking, ranking_display
from .submission_policy import submission_is_held


CALL_LABELS = {
    "experiment_planning": "실험 계획", "code_writing": "코드 작성·수정",
    "workspace_code_writing": "코드 작성·수정", "plan_translation": "계획 번역",
    "user_insight_interpretation": "인사이트 해석", "user_summary_card": "결과 요약",
    "experiment_question": "실험 질의", "result_analysis": "결과 분석",
}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _tokens(rows: list[dict[str, Any]], key: str) -> str:
    values = []
    for row in rows:
        value = row.get(key)
        if key == "total_tokens" and value is None:
            if _number(row.get("input_tokens")) and _number(row.get("output_tokens")):
                value = row["input_tokens"] + row["output_tokens"]
        if _number(value):
            values.append(value)
    if not values:
        return "집계되지 않음"
    suffix = " (일부 집계)" if len(values) != len(rows) else ""
    return f"{int(sum(values)):,}" + suffix


def _fields(items: list[tuple[str, Any]]) -> str:
    return '<dl class="trial-detail-fields">' + "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>"
        for label, value in items
    ) + "</dl>"


def _score(value: Any, base: Any) -> str:
    if not _number(value):
        return "기록 없음"
    delta = f" (기준 대비 {value - base:+.8f})" if _number(base) else ""
    return f"{value:.8f}" + delta


def _seconds(value: Any) -> str:
    if not _number(value) or value < 0:
        return "시간 미기록"
    minutes, seconds = divmod(value, 60)
    return f"{int(minutes):,}분 {seconds:.1f}초" if minutes else f"{seconds:.1f}초"


def _metric(label: str, value: str, secondary: str = "") -> str:
    extra = f'<small>{escape(secondary)}</small>' if secondary else ''
    return f'<div><dt>{escape(label)}</dt><dd><strong>{escape(value)}</strong>{extra}</dd></div>'


def _timestamp(value: Any) -> str:
    if not isinstance(value, str):
        return "미기록"
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone(timedelta(hours=9))).strftime('%m/%d %H:%M:%S KST')
    except ValueError:
        return "미기록"


def _cost(calls: list[dict[str, Any]], exchange_rate: str) -> str:
    known = [Decimal(call["usd"]) for call in calls if call.get("usd") is not None]
    if not known:
        return "계산 불가"
    amount = sum(known, Decimal(0))
    suffix = " (일부 계산)" if len(known) != len(calls) else ""
    displayed = amount.quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
    return f"${displayed:.5f} · 약 {amount * Decimal(exchange_rate):,.1f}원" + suffix


def _usage_cost_table(groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]], exchange_rate: str) -> str:
    content = '<div class="table-wrap trial-cost-desktop"><table class="trial-call-table trial-cost-table"><thead><tr>'
    mobile = '<div class="trial-usage-list">'
    columns = ["단계", "API / 모델", "입력", "캐시 읽기", "출력", "합계", "예상 비용"]
    content += "".join(f"<th>{label}</th>" for label in columns) + "</tr></thead><tbody>"
    for rows, costs in groups:
        row = rows[0]
        provider = row.get("provider")
        label = PROVIDER_LABELS.get(provider, str(provider or "API 미기록"))
        api = f"{label} / {row.get('model') or '모델 미기록'}"
        stage = CALL_LABELS.get(row.get("call_type"), "기타")
        model = str(row.get('model') or '모델 미기록')
        usd, _, won = _cost(costs, exchange_rate).partition(' · ')
        counts = [_tokens(rows, key) for key in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'total_tokens')]
        reasons = list(dict.fromkeys(cost["reason"] for cost in costs if cost.get("reason")))
        content += (
            f'<tr title="{escape("; ".join(reasons), quote=True)}"><td><strong>{escape(stage)}</strong><small>{len(rows)}회 호출</small></td>'
            f'<td title="{escape(api, quote=True)}"><strong>{escape(model)}</strong><small>{escape(label)}</small></td>'
            + ''.join(f'<td>{escape(count)}</td>' for count in counts)
            + f'<td><strong>{escape(usd)}</strong><small>{escape(won)}</small></td></tr>'
        )
        mobile += (
            '<article class="trial-usage-row"><header><div>'
            f'<strong>{escape(stage)}</strong><small>{escape(model)} · {len(rows)}회 호출</small><small>{escape(label)}</small>'
            f'</div><div class="trial-usage-cost"><strong>{escape(usd)}</strong><small>{escape(won)}</small></div></header>'
            + _fields(list(zip(['입력', '캐시 읽기', '출력', '합계'], counts))) + '</article>'
        )
    return content + "</tbody></table></div>" + mobile + '</div>'


def render_trial_detail_popup(competition: str, trial_id: str, db_path: Path | None = None) -> str:
    # Validate identifiers before accessing per-trial artifact paths.
    if not re.fullmatch(r"[\w-]+", competition) or not re.fullmatch(r"trial_\d+", trial_id):
        raise ValueError("Invalid trial identifier")
    detail = get_trial_detail(competition, trial_id, db_path)
    summary = detail.get("summary")
    if not summary:
        raise FileNotFoundError(trial_id)
    out_dir = trial_dir(competition, trial_id)
    source = summary.get("source_trial_id")
    base = get_trial_summary(competition, source, db_path) if source else {}
    base = base or {}
    submission = read_trial_json(out_dir, "submission_run.json")
    latest_submission = next(iter(detail.get("submissions") or []), {})
    submit_status = submission.get("status") or latest_submission.get("status")
    if submission_is_held(competition):
        submit_label = '제출 보류 · 사용자 승인 전까지 업로드하지 않는 검증 실험'
    elif submit_status == "duplicate_submission":
        submit_label = f"중복 제출 생략 · {submission.get('duplicate_of_trial_id') or '이전 회차'}와 동일한 제출 파일"
    else:
        submit_label = {
            "submitted": "제출 완료", "completed": "제출 완료", "failed": "제출 실패",
            "pending": "제출 대기", "skipped": "제출 생략",
        }.get(submit_status, "제출 기록 있음" if submit_status else "미제출")
    status_label = {
        "completed": "완료", "failed": "실패", "running": "실행 중",
        "planned": "계획 완료", "ready": "계획 완료", "blocked": "중단",
    }.get(summary.get("status"), "상태 확인 필요")
    content = '<section class="trial-detail-section"><h3>실험 결과</h3>' + _fields([
        ("실행 상태", status_label), ("기준 회차", source or "없음"),
        ("평가 지표", str(summary.get("metric") or "미기록") + " · " +
         ("낮을수록 좋음" if summary.get("objective") == "minimize" else
          "높을수록 좋음" if summary.get("objective") == "maximize" else "목표 방향 미기록")),
    ]) + f'<p class="trial-submission-state">{escape(submit_label)}</p>' + "</section>"

    if summary.get('lb_score') is not None or submit_status in {'submitted', 'recorded', 'duplicate_submission'}:
        rank = ranking_display(get_trial_ranking(competition, trial_id, db_path=db_path))
        content += (
            '<section class="trial-detail-section" data-trial-ranking><h3>대회 순위</h3>'
            '<dl class="trial-detail-fields">'
            f'<div><dt>현재 순위 / 전체 제출 팀</dt><dd data-ranking-position>{escape(rank["position"])}</dd></div>'
            f'<div><dt>상위 비율</dt><dd data-ranking-percentile>{escape(rank["percentile"])}</dd></div>'
            f'<div><dt>조회 시점</dt><dd data-ranking-time>{escape(_timestamp(rank["checked_at"]))}</dd></div>'
            f'</dl><p class="trial-detail-note" data-ranking-note>{escape(rank["note"])}</p></section>'
        )

    delta = read_trial_json(out_dir, "pipeline_delta_applied.json")
    changes = [item for item in delta.get("changes", []) if isinstance(item, dict) and item.get("stage_id")]
    # Planned change_details in executed_trial_facts are not proof of an applied change.
    changed_stages = ", ".join(dict.fromkeys(_stage_name(item["stage_id"]) for item in changes))
    content += '<section class="trial-detail-section trial-change-section"><h3>변경 사항</h3>' + _fields([
        ("실제 변경 확인 단계", changed_stages or "확인 기록 없음"),
    ])
    for change in changes:
        if change["stage_id"] != "model_definition":
            continue
        before = (change.get("before") or {}).get("structured_details") or {}
        after = (change.get("after") or {}).get("structured_details") or {}
        if before.get("estimator") != after.get("estimator"):
            content += _fields([("모델 변경", f"{before.get('estimator') or '기록 없음'} → {after.get('estimator') or '기록 없음'}")])
        old_params, new_params = before.get("parameters") or {}, after.get("parameters") or {}
        for key in sorted(set(old_params) | set(new_params)):
            if old_params.get(key) != new_params.get(key):
                content += _fields([(f"파라미터 {key}", f"{old_params.get(key, '미기록')} → {new_params.get(key, '미기록')}")])
    korean_plan = summary.get("plan_summary") or ""
    if re.search(r"[가-힣]", korean_plan):
        content += _fields([("계획된 변경", korean_plan)])
    insight = user_insight_trial_records(competition).get(trial_id) or {}
    if insight:
        content += _fields([("사용자 인사이트", f"{insight.get('source_trial_id') or '이전 회차'} 의견"),
                            ("반영 상태", "반영 확인" if insight.get("status") in {"applied", "completed", "evaluated"}
                             else "반영 확인 전")])
        if insight.get("raw_text"):
            content += _fields([("인사이트 내용", insight["raw_text"])])
    content += "</section>"

    metrics = read_trial_json(out_dir, "metrics.json")
    recorded = read_trial_json(out_dir, "trial_detail_metrics.json")
    run = read_trial_json(out_dir, "auto_loop_trial.json")
    execution = resolve_execution_info(out_dir, recorded=recorded, metrics=metrics, loop=run,
                                       workspace=read_trial_json(out_dir, "workspace_run.json"))
    is_running = execution['recording_status'] == 'running'
    is_planned = summary.get('status') in {'planned', 'ready'} and not run.get('status') and not is_running
    missing = '실행 전' if is_planned else '미기록'
    duration = '측정 중' if is_running else _seconds(execution['duration_seconds']) if execution['duration_seconds'] is not None else missing
    training_time = execution['fit_seconds'] if execution['fit_seconds'] is not None else execution['training_seconds']
    training_label = '모델 학습 시간' if execution['fit_seconds'] is not None else '학습 단계 시간' if training_time is not None else '학습 시간'
    duration_label = '파이프라인 실행 시간' if execution['duration_scope'] == 'pipeline' and execution['duration_seconds'] is not None else '회차 처리 시간'
    content += '<section class="trial-detail-section"><h3>실행 정보</h3>' + _fields([
        (duration_label, duration),
        (training_label, _seconds(training_time) if training_time is not None else '수집 중' if is_running else missing),
        ('코드 작성 재시도', f"{execution['code_writer_retries']}회" if execution['code_writer_retries'] is not None else missing),
    ])
    if execution['started_at'] or execution['finished_at']:
        content += _fields([('실행 시작', _timestamp(execution['started_at'])),
                            ('실행 종료', _timestamp(execution['finished_at']) if execution['finished_at'] else '실행 중' if is_running else missing)])
    elif not is_planned and training_time is None and execution['duration_seconds'] is None:
        content += '<p class="trial-detail-note">이 회차의 원본 산출물에 실행 시간이 기록되지 않았습니다.</p>'
    content += '</section>'
    summary_content = content

    rows = trial_usage_rows(competition, trial_id) or detail.get("token_usage") or []
    estimate = estimate_trial_cost(rows, recorded.get("cost_estimate"))
    calls = estimate["calls"]
    exchange_rate = estimate["reference_krw_per_usd"]
    content = '<section class="trial-detail-section"><h3>토큰 사용량</h3>' + _fields([
        ("입력 토큰", _tokens(rows, "input_tokens")),
        ("출력 토큰", _tokens(rows, "output_tokens")), ("캐시 입력 토큰", _tokens(rows, "cached_input_tokens")),
        ("기록된 모델 호출", f"{len(rows):,}회" if rows else "집계되지 않음"),
    ])
    if rows:
        groups: dict[tuple, tuple[list, list]] = {}
        for row, cost in zip(rows, calls):
            key = (CALL_LABELS.get(row.get("call_type"), "기타"), row.get("provider"), row.get("model"))
            group_rows, group_costs = groups.setdefault(key, ([], []))
            group_rows.append(row)
            group_costs.append(cost)
        content += '<h4>단계별 API 사용량·비용</h4>' + _usage_cost_table(list(groups.values()), exchange_rate)
        content += '<details><summary>호출별 사용량·비용</summary>' + _usage_cost_table(
            [([row], [cost]) for row, cost in zip(rows, calls)], exchange_rate) + '</details>'
        content += '<details class="trial-cost-basis"><summary>계산 기준</summary>' + _fields([
            ("단가 기준일", estimate["pricing_date"] + " · 일반 API 단가"),
            ("참고 환율", f"1달러 = {Decimal(exchange_rate):,.0f}원 · 고정 참고값"),
            ("비용 범위", "API 토큰 비용 · AWS·세금 제외"),
        ])
        assumptions = list(dict.fromkeys(note for cost in calls for note in cost.get("assumptions", [])))
        if assumptions:
            content += _fields([("계산 가정", "; ".join(assumptions))])
        if estimate["unpriced_calls"]:
            content += _fields([("미계산 호출", f"{estimate['unpriced_calls']}회 · 단가 또는 사용량 확인 필요")])
        content += '</details>'
    cost, _, won = _cost(calls, exchange_rate).partition(' · ')
    local, _, local_delta = _score(summary.get('local_score'), base.get('local_score')).partition(' (')
    lb, _, lb_delta = _score(summary.get('lb_score'), base.get('lb_score')).partition(' (')
    overview = '<dl class="trial-detail-overview">' + ''.join([
        _metric('로컬 CV', local, local_delta.rstrip(')')),
        _metric('공개 LB', lb, lb_delta.rstrip(')')),
        _metric('총 사용 토큰', _tokens(rows, 'total_tokens'), f'{len(rows)}회 모델 API 호출' if rows else ''),
        _metric('총 예상 API 비용', cost, won),
    ]) + '</dl>'
    tabs = ('<div class="trial-detail-tabs" role="tablist" aria-label="회차 상세">'
            '<button type="button" role="tab" id="trial-summary-tab" aria-controls="trial-summary-panel" aria-selected="true" data-detail-tab="summary">실험 요약</button>'
            '<button type="button" role="tab" id="trial-cost-tab" aria-controls="trial-cost-panel" aria-selected="false" tabindex="-1" data-detail-tab="cost">토큰·비용</button></div>')
    return (overview + tabs + '<div id="trial-summary-panel" role="tabpanel" aria-labelledby="trial-summary-tab" data-detail-panel="summary">'
            + summary_content + '</div><div id="trial-cost-panel" role="tabpanel" aria-labelledby="trial-cost-tab" data-detail-panel="cost" hidden>'
            + content + '</section></div>')
