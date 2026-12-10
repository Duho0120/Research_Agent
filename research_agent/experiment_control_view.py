"""Read-only, on-demand usage summary for the experiment control dialog."""
from __future__ import annotations

import re
from html import escape

from .paths import trial_dir
from .token_cost_policy import PROVIDER_LABELS, estimate_trial_cost
from .trial_artifacts import read_trial_json
from .trial_detail_record import trial_usage_rows
from .trial_detail_view import CALL_LABELS, _cost, _tokens


def render_control_history(competition: str, snapshot: dict) -> str:
    latest = snapshot.get("latest") or {}
    trial_id = snapshot.get("last_completed_trial")
    if not trial_id and latest.get("status") not in {"planned", "ready", "running"}:
        trial_id = latest.get("trial_id")
    if not trial_id:
        return '<p class="control-empty">아직 실행한 회차가 없습니다.</p>'
    if not re.fullmatch(r"[A-Za-z0-9_-]+", competition) or not re.fullmatch(r"trial_\d+", str(trial_id)):
        raise ValueError("Invalid experiment or trial")
    recorded = read_trial_json(trial_dir(competition, trial_id), "trial_detail_metrics.json")
    rows = trial_usage_rows(competition, trial_id) or recorded.get("token_usage") or []
    heading = f'<p class="control-history-trial">{escape(str(trial_id))}</p>'
    if not rows:
        return heading + '<p class="control-empty">사용량 미집계 · 이 회차에 기록된 API 사용량이 없습니다.</p>'
    estimate = estimate_trial_cost(rows, recorded.get("cost_estimate"))
    groups: dict[tuple, tuple[list, list]] = {}
    for row, cost in zip(rows, estimate["calls"]):
        key = (CALL_LABELS.get(row.get("call_type"), "기타"), row.get("provider"), row.get("model"))
        grouped_rows, grouped_costs = groups.setdefault(key, ([], []))
        grouped_rows.append(row)
        grouped_costs.append(cost)
    content = heading + '<table class="control-usage-table"><thead><tr><th scope="col">단계 / 모델</th><th scope="col">토큰</th><th scope="col">추정 비용</th></tr></thead><tbody>'
    for (stage, provider, model), (grouped_rows, grouped_costs) in groups.items():
        api = PROVIDER_LABELS.get(provider, str(provider or "API 미기록"))
        cost = _cost(grouped_costs, estimate["reference_krw_per_usd"]).split(" · ")[0]
        if any(item.get("usd") is None for item in grouped_costs) and cost != "계산 불가":
            cost += " (일부)"
        content += (
            f'<tr><td>{escape(stage)}<small>{escape(str(model or "모델 미기록"))}</small>'
            f'<small>{escape(api)}</small></td><td>{escape(_tokens(grouped_rows, "total_tokens"))}</td>'
            f'<td>{escape(cost)}</td></tr>'
        )
    content += '</tbody></table><div class="control-usage-total">'
    content += f'<span>{escape(_tokens(rows, "total_tokens"))} 토큰</span>'
    content += f'<strong>{escape(_cost(estimate["calls"], estimate["reference_krw_per_usd"]))}</strong></div>'
    content += '<p class="control-history-note">기록된 이전 회차 사용량 기준의 추정치이며 실제 청구 금액과 다를 수 있습니다. 다음 회차 비용을 보장하지 않습니다.</p>'
    return content
