from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from . import paths
from .agents.code_writer_adapter import create_llm_client, provider_log_name
from .agents.memory import log_token_usage
from .paths import competition_memory_dir, competition_submissions_dir
from .policies import load_policy, resolve_model_for_call, openai_reasoning_options
from .store import write_text
from .trial_decision import MAX_AXIS_NO_IMPROVE_ATTEMPTS, load_latest_decision_context
from .insight_requests import VERSION as REQUEST_VERSION, extract_requests, is_environment_axis
from .insight_journal import transactional


class InsightClient(Protocol):
    def create_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        ...


# Once an insight reaches one of these statuses, its lifecycle is over and it must
# never be matched again by trial-id lookups. A stale target_trial otherwise left
# on an already-finished insight could get "resurrected" and misapplied to an
# unrelated later trial that happens to reuse the same trial id or axis.
_TERMINAL_INSIGHT_STATUSES = {"superseded", "completed", "exhausted"}


def insight_target_trial(record: dict[str, Any]) -> str | None:
    if record.get('scope')=='sequential_trial':return record.get('target_trial')
    if record.get("scope", "next_trial") == "next_trial" and record.get("source_trial_id"):
        return _next_trial_id(str(record.get("source_trial_id") or ""))
    return record.get("target_trial")


def insight_is_pending(record: dict[str, Any]) -> bool:
    # Submission evaluation must never reopen an executed next-trial request.
    return (
        record.get("status") in {"pending", "planned"}
        and not record.get("application_check")
        and not record.get("applied_trials")
        and not record.get("result")
    )

# Markers for "this really is an ensemble meta-estimator". Listing only
# voting/stacking rejected legitimate implementations -- a BaggingRegressor
# wrapping the base model is a textbook ensemble, but failed verification and
# blocked the trial. Deliberately excludes plain boosting/forest names
# (GradientBoosting, HistGradientBoosting, RandomForest, ExtraTrees): those are
# internally ensembles, so accepting them would let an unchanged base model
# trivially satisfy "the user's ensemble idea was implemented".
ENSEMBLE_ESTIMATOR_MARKERS = [
    "voting",
    "stacking",
    "bagging",
    "adaboost",
    "ada_boost",
    "blend",
    "ensemble",
]


AXIS_KEYWORDS = {
    "execution_environment": ["gpu", "cpu", "xpu", "cuda", "jetson", "젯슨", "실행 환경"],
    "model_ensemble": ["ensemble", "앙상블", "blend", "stack", "voting", "soft vote", "hard vote"],
    "validation_review": ["validation", "cv", "split", "leak", "overfit", "검증", "누수", "과적합"],
    "feature_engineering": ["feature", "title", "family", "cabin", "ticket", "파생변수", "피처", "특성"],
    "preprocessing": ["preprocess", "imputer", "imputation", "encoding", "encoder", "scaler", "normalization", "전처리"],
    "hyperparameter_tuning": ["hyperparameter", "parameter", "learning_rate", "max_depth", "regularization", "하이퍼파라미터"],
    "model_family": ["model", "forest", "boost", "xgboost", "lightgbm", "catboost", "모델"],
    "submission_strategy": ["submit", "submission", "leaderboard", "lb", "제출"],
}


def new_insight_id(competition: str, trial_id: str, text: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    digest = hashlib.sha1(f"{competition}|{trial_id}|{text}|{stamp}".encode("utf-8")).hexdigest()[:8]
    return f"insight_{stamp}_{digest}"


def interpret_user_insight(
    text: str,
    *,
    competition: str | None = None,
    trial_id: str | None = None,
    allow_api: bool = False,
    client: InsightClient | None = None,
) -> dict[str, Any]:
    requests=extract_requests(text)
    if requests:
        interpretations=[]
        for request in requests:
            item=_interpretation(request['axis'],request['text'],confidence=.95,source='rules',matched=[])
            item['extraction_source']='explicit_requests'
            item['request_text']=request['text']
            if request.get('execution_request'):item['execution_request']=request['execution_request']
            interpretations.append(item)
        result=dict(interpretations[0])
        result['request_parser_version']=REQUEST_VERSION
        if len(interpretations)>1:result['requests']=interpretations
        if allow_api and any(item['axis']=='user_insight' for item in interpretations):
            return _interpret_with_low_cost_llm(text,fallback=result,competition=competition,trial_id=trial_id,client=client)
        return result
    return _interpret_single_insight(text,competition=competition,trial_id=trial_id,allow_api=allow_api,client=client)


def _interpret_single_insight(text, *, competition=None, trial_id=None, allow_api=False, client=None):
    lowered = text.casefold()
    matched = {
        axis: [token for token in tokens if token.casefold() in lowered]
        for axis, tokens in AXIS_KEYWORDS.items() if axis!='execution_environment'
    }
    matched = {axis: tokens for axis, tokens in matched.items() if tokens}
    if "model_ensemble" in matched:
        return _interpretation(
            "model_ensemble",
            text,
            confidence=0.98,
            source="rules",
            matched=matched["model_ensemble"],
        )
    if len(matched) == 1:
        axis = next(iter(matched))
        return _interpretation(axis, text, confidence=0.95, source="rules", matched=matched[axis])
    if matched:
        axis = max(matched, key=lambda item: (len(matched[item]), -list(AXIS_KEYWORDS).index(item)))
        rule_result = _interpretation(axis, text, confidence=0.6, source="rules_ambiguous", matched=matched[axis])
    else:
        rule_result = _interpretation("user_insight", text, confidence=0.25, source="rules_unclassified", matched=[])
    rule_result["needs_llm"] = True
    if not allow_api and client is None:
        return rule_result
    return _interpret_with_low_cost_llm(
        text,
        fallback=rule_result,
        competition=competition,
        trial_id=trial_id,
        client=client,
    )


def strategy_for_axis(axis: str) -> str:
    return {
        "model_ensemble": "model_ensemble",
        "validation_review": "validation_review",
        "feature_engineering": "feature_engineering",
        "preprocessing": "preprocessing",
        "hyperparameter_tuning": "hyperparameter_tuning",
        "model_family": "model_family_change",
        "submission_strategy": "submission_strategy",
        "execution_environment": "execution_environment",
    }.get(axis, "controlled_refinement")


@transactional
def register_user_insight(feedback: dict[str, Any], interpretation: dict[str, Any]) -> dict[str, Any]:
    competition = str(feedback.get("competition") or "")
    trial_id = str(feedback.get("trial_id") or "")
    insight_id = str(feedback.get("insight_id") or new_insight_id(competition, trial_id, str(feedback.get("user_feedback") or "")))
    path = competition_memory_dir(competition) / "user_insights.jsonl"
    rows = _read_jsonl(path)
    for row in rows:
        if insight_is_pending(row) or row.get('status')=='queued':
            row["status"] = "superseded"
            row["superseded_by"] = insight_id
    record = {
        "schema_version": "1.0",
        "insight_id": insight_id,
        "competition": competition,
        "source_trial_id": trial_id,
        "raw_text": feedback.get("user_feedback"),
        "created_at": feedback.get("time"),
        "status": "pending",
        "scope": feedback.get("scope") or "next_trial",
        "interpretation": interpretation,
        "axis": interpretation.get("axis"),
        "target_trial": _next_trial_id(trial_id),
        "base_trial_id": None,
        "baseline_lb_score": None,
        "attempt": 0,
        "attempt_limit": MAX_AXIS_NO_IMPROVE_ATTEMPTS,
        "applied_trials": [],
        "result": None,
    }
    from .insight_queue import sequence_records
    additions=sequence_records(record,interpretation)
    rows.extend(additions)
    _write_jsonl(path, rows)
    return {**additions[0],'request_queue':[{'insight_id':item['insight_id'],'axis':item['axis'],'text':item.get('request_text') or item.get('raw_text'),'status':item['status']} for item in additions]}


def migrate_legacy_user_insights(competition: str) -> dict[str, Any]:
    feedback_path = competition_memory_dir(competition) / "user_feedback.jsonl"
    feedback_rows = _read_jsonl(feedback_path)
    migrated: list[str] = []
    for feedback in feedback_rows:
        if feedback.get("topic") != "user_insight" or feedback.get("scope") != "next_trial":
            continue
        if feedback.get("insight_id"):
            continue
        source_trial_id = str(feedback.get("trial_id") or "")
        raw_text = str(feedback.get("user_feedback") or "")
        digest = hashlib.sha1(
            f"{competition}|{source_trial_id}|{feedback.get('time')}|{raw_text}".encode("utf-8")
        ).hexdigest()[:12]
        insight_id = f"insight_legacy_{digest}"
        feedback["competition"] = competition
        feedback["insight_id"] = insight_id
        interpretation = interpret_user_insight(raw_text)
        record = register_user_insight(feedback, interpretation)
        target_trial = _next_trial_id(source_trial_id)
        if target_trial:
            context = _load_json(paths.project_root() / "experiments" / competition / target_trial / "continuation_context.json")
            decision = context.get("decision_context") if isinstance(context.get("decision_context"), dict) else {}
            override = decision.get("user_insight_override") if isinstance(decision.get("user_insight_override"), dict) else {}
            update_user_insight_record(
                competition,
                insight_id,
                status="planned",
                target_trial=target_trial,
                base_trial_id=override.get("base_trial_id"),
                baseline_lb_score=_score(override.get("baseline_lb_score"), override.get("base_lb_score")),
                attempt=int(override.get("axis_attempt_count") or 1),
            )
            facts = _load_json(
                paths.project_root() / "experiments" / competition / target_trial / "internal" / "executed_trial_facts.json"
            )
            if facts:
                mark_user_insight_applied(competition, target_trial, facts)
                submitted = lb_score_for_trial(competition, target_trial)
                if submitted is not None:
                    evaluate_user_insight_submission(
                        competition,
                        target_trial,
                        submitted,
                        objective=str((facts.get("scores") or {}).get("objective") or "maximize"),
                    )
        migrated.append(str(record["insight_id"]))
    if migrated:
        _write_jsonl(feedback_path, feedback_rows)
    return {"competition": competition, "migrated": migrated, "count": len(migrated)}


def latest_user_insight_record(competition: str, source_trial_id: str | None = None) -> dict[str, Any] | None:
    rows = [
        row
        for row in _read_jsonl(competition_memory_dir(competition) / "user_insights.jsonl")
        # A structurally verified insight is already consumed for planning.
        # Its later leaderboard score may be recorded separately, but it must
        # not keep the dashboard banner open or be selected for another trial.
        if insight_is_pending(row)
    ]
    if source_trial_id:
        exact = [row for row in rows if row.get("source_trial_id") == source_trial_id]
        return exact[-1] if exact else None
    return rows[-1] if rows else None


def user_insight_record_by_id(competition: str, insight_id: str) -> dict[str, Any] | None:
    for row in reversed(_read_jsonl(competition_memory_dir(competition) / "user_insights.jsonl")):
        if row.get("insight_id") == insight_id:
            return row
    return None


@transactional
def update_user_insight_record(competition: str, insight_id: str, **updates: Any) -> dict[str, Any] | None:
    path = competition_memory_dir(competition) / "user_insights.jsonl"
    rows = _read_jsonl(path)
    target = None
    for row in rows:
        if row.get("insight_id") == insight_id:
            if row.get('status')=='superseded' and updates.get('status') is not None:
                updates={**updates,'status':'superseded'}
            row.update(updates)
            target = row
    if target and any(key in updates for key in ('author_user_id','author_name')):
        for row in rows:
            if target.get('batch_id') and row.get('batch_id')==target['batch_id']:
                for key in ('author_user_id','author_name'):
                    if key in updates:row[key]=updates[key]
    if target is not None:
        _write_jsonl(path, rows)
    return target


def build_next_trial_user_insight_override(
    competition: str,
    source_trial_id: str,
    next_trial_id: str,
    *,
    allow_api: bool = False,
    insight_client: InsightClient | None = None,
) -> dict[str, Any] | None:
    from .insight_queue import activate_next_request
    activated=activate_next_request(competition,source_trial_id,next_trial_id)
    if activated and activated.get('status')=='blocked':return activated
    insight = ({'insight_id':activated['insight_id'],'user_feedback':activated.get('request_text') or activated['raw_text']} if activated else latest_next_trial_user_insight(competition, source_trial_id))
    if not insight:
        return None

    if _next_trial_id(source_trial_id) != next_trial_id:
        return None
    feedback_insight_id = str(insight.get("insight_id") or "")
    record = (user_insight_record_by_id(competition, feedback_insight_id)
              if feedback_insight_id else latest_user_insight_record(competition, source_trial_id))
    if record is not None and (not insight_is_pending(record) or insight_target_trial(record) != next_trial_id):
        return None
    if record is None:
        interpretation = interpret_user_insight(
            str(insight.get("user_feedback") or ""),
            competition=competition,
            trial_id=source_trial_id,
            allow_api=allow_api,
            client=insight_client,
        )
        feedback_record = dict(insight)
        feedback_record.setdefault("competition", competition)
        feedback_record.setdefault("trial_id", source_trial_id)
        feedback_record.setdefault("scope", "next_trial")
        record = register_user_insight(feedback_record, interpretation)
    from .insight_queue import upgrade_pending_request
    record=upgrade_pending_request(competition,record)
    if not insight_is_pending(record):return None
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    if interpretation.get("needs_llm") and allow_api:
        interpretation = interpret_user_insight(
            str(record.get("raw_text") or insight.get("user_feedback") or ""),
            competition=competition,
            trial_id=source_trial_id,
            allow_api=True,
            client=insight_client,
        )
        record = update_user_insight_record(
            competition,
            str(record["insight_id"]),
            interpretation=interpretation,
            axis=interpretation.get("axis"),
        ) or record
    axis = str(interpretation.get("axis") or axis_from_user_insight(str(insight.get("user_feedback") or "")))
    insight_id = str(record.get("insight_id") or insight.get("insight_id") or "")
    prior = _latest_prior_user_insight_context(competition, axis, insight_id=insight_id)
    best = best_submitted_trial_by_lb(competition)
    objective = str((best or {}).get("objective") or "maximize").lower()
    if objective not in {"maximize", "minimize"}:
        objective = "maximize"

    source_score = lb_score_for_trial(competition, source_trial_id)
    prior_baseline_score = _score((prior or {}).get("baseline_lb_score"), (prior or {}).get("base_lb_score"))
    best_score = _score((best or {}).get("lb_score"))
    source_improved = (
        _is_better(source_score, prior_baseline_score, objective)
        if prior_baseline_score is not None
        else False
    )
    prior_count = int((prior or {}).get("axis_attempt_count") or 0)
    already_planned=record.get('status')=='planned' and insight_target_trial(record)==next_trial_id
    prior_base_trial = str((prior or {}).get("base_trial_id") or "")
    base_trial_id = source_trial_id if source_improved else str((best or {}).get("trial_id") or prior_base_trial or source_trial_id)
    decision_context = load_latest_decision_context(competition)
    from .insight_queue import local_or_sequence_base
    base_trial_id=local_or_sequence_base(competition,source_trial_id,record,decision_context,base_trial_id)
    if already_planned and record.get('base_trial_id'):base_trial_id=str(record['base_trial_id'])
    baseline_lb_score = source_score if source_improved else (prior_baseline_score if prior_baseline_score is not None else best_score)
    attempt_count = 1 if source_improved or prior_count <= 0 else min(prior_count + 1, MAX_AXIS_NO_IMPROVE_ATTEMPTS)
    if already_planned:attempt_count=int(record.get('attempt') or 1)

    exhausted = (
        not already_planned and prior_count >= MAX_AXIS_NO_IMPROVE_ATTEMPTS
        and not source_improved
        and bool(prior)
    )
    if exhausted:
        update_user_insight_record(competition, insight_id, status="exhausted", attempt=prior_count)
        return {
            "status": "exhausted",
            "reason": "user_insight_axis_attempt_limit_reached",
            "user_feedback": insight,
            "active_axis": axis,
            "axis_attempt_count": prior_count,
            "axis_attempt_limit": MAX_AXIS_NO_IMPROVE_ATTEMPTS,
            "base_trial_id": base_trial_id,
            "next_trial_id": next_trial_id,
            "insight_id": insight_id,
        }

    previous_axis = decision_context.get("active_axis")
    from .insight_context import context_for_record
    full_context=context_for_record(record)
    selected_text=str(full_context['selected_request'])
    selected_feedback={**insight,'user_feedback':selected_text}
    override = {
        "status": "active",
        "reason": "user_insight_override",
        "competition": competition,
        "source_trial_id": source_trial_id,
        "next_trial_id": next_trial_id,
        "user_feedback": selected_feedback,
        "user_insight": selected_text,
        "selected_request_text": selected_text,
        "insight_context": full_context,
        "insight_id": insight_id,
        "interpretation": interpretation,
        "request_parser_version": record.get('request_parser_version'),
        "execution_request": interpretation.get('execution_request'),
        "request_sequence": {'index':record.get('request_index',1),'count':record.get('request_count',1),'batch_id':record.get('batch_id')},
        "planner_constraints": [
            full_context['policy'],
            'Apply only this selected user request in this trial. Deferred requests belong to later trials.',
            'A queued request takes one evaluated trial before advancing, regardless of score improvement; do not spend three attempts first.',
        ] + ([
            'execution_environment is explicitly researcher-requested. Preserve model method, features, preprocessing, split, optimizer, batch size, epochs and precision.',
            'Check the requested device/platform before training. Stop and report an unavailable target; do not silently claim a CPU fallback satisfies the request.',
            'Do not install drivers/packages, deploy remotely, or change mixed precision/compilation merely to satisfy this request. Report any required preparation.',
            'Record the actual fitted model device and execution host in measured metadata.',
        ] if is_environment_axis(axis) else []),
        "active_axis": axis,
        "axis_attempt_count": attempt_count,
        "axis_attempt_limit": MAX_AXIS_NO_IMPROVE_ATTEMPTS,
        "base_trial_id": base_trial_id,
        "best_trial_by_submission": best,
        "source_lb_score": source_score,
        "base_lb_score": lb_score_for_trial(competition, base_trial_id),
        "baseline_lb_score": baseline_lb_score,
        "previous_active_axis": previous_axis,
        "previous_active_axis_status": (
            "paused/superseded_by_user_insight" if previous_axis and previous_axis != axis else None
        ),
        "source_improved_submission_score": source_improved,
        "policy": [
            "When next_trial user insight exists, choose the best submitted trial by LB/public score as base.",
            "Prioritize the user insight axis over any existing active axis for the next trial.",
            "Do not reject the previous active axis; mark it paused/superseded_by_user_insight.",
            "Start a new user-insight axis at attempt 1/3.",
            "This instruction applies only to next_trial_id, regardless of its score or submission outcome.",
            "Later trials use the normal research policy without inheriting this user instruction.",
        ],
    }
    saved_request=update_user_insight_record(
        competition,
        insight_id,
        status="planned",
        target_trial=next_trial_id,
        base_trial_id=base_trial_id,
        baseline_lb_score=baseline_lb_score,
        attempt=attempt_count,
    )
    if saved_request is not None and not insight_is_pending(saved_request):return None
    return override


def latest_next_trial_user_insight(competition: str, source_trial_id: str | None = None) -> dict[str, Any] | None:
    path = competition_memory_dir(competition) / "user_feedback.jsonl"
    rows = _read_jsonl(path)
    scoped = [
        row
        for row in rows
        if row.get("topic") == "user_insight" and row.get("scope") == "next_trial" and row.get("user_feedback")
    ]
    if not scoped:
        return None
    if source_trial_id:
        # A `next_trial` instruction belongs to the exact source trial where
        # the user entered it. Falling back to the most recent instruction
        # resurrects an already-consumed insight on every later trial.
        for row in reversed(scoped):
            if row.get("trial_id") == source_trial_id:
                return row
        return None
    return scoped[-1]


def axis_from_user_insight(text: str) -> str:
    return str(interpret_user_insight(text).get("axis") or "user_insight")


def best_submitted_trial_by_lb(competition: str) -> dict[str, Any] | None:
    rows = submitted_score_rows(competition)
    rows = [row for row in rows if _score(row.get("lb_score")) is not None]
    if not rows:
        return None
    objective = str(rows[-1].get("objective") or "maximize").lower()
    if objective == "minimize":
        return min(rows, key=lambda row: float(row["lb_score"]))
    return max(rows, key=lambda row: float(row["lb_score"]))


def lb_score_for_trial(competition: str, trial_id: str | None) -> float | None:
    if not trial_id:
        return None
    candidates = [row for row in submitted_score_rows(competition) if row.get("trial_id") == trial_id]
    if not candidates:
        return None
    scored = [_score(row.get("lb_score")) for row in candidates]
    scored = [value for value in scored if value is not None]
    return scored[-1] if scored else None


def submitted_score_rows(competition: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_manual_metrics_rows(competition))
    rows.extend(_manual_summary_rows(competition))
    rows.extend(_submission_log_rows(competition))
    rows.extend(_trial_submission_rows(competition))
    return _dedupe_rows(rows)


def _manual_metrics_rows(competition: str) -> list[dict[str, Any]]:
    base = paths.project_root() / "demo_workspaces" / competition / "manual_trials"
    rows: list[dict[str, Any]] = []
    for path in sorted(base.glob("trial_*/metrics.json")):
        value = _load_json(path)
        if not value:
            continue
        trial_id = str(value.get("trial_id") or path.parent.name)
        rows.append(
            {
                "trial_id": trial_id,
                "local_score": _score(value.get("local_score"), value.get("cv_score")),
                "lb_score": _score(value.get("kaggle_lb_score"), value.get("lb_score")),
                "objective": value.get("objective") or "maximize",
                "source": str(path.as_posix()),
            }
        )
    return rows


def _manual_summary_rows(competition: str) -> list[dict[str, Any]]:
    path = paths.project_root() / "demo_workspaces" / competition / "manual_trials" / "summary.csv"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    "trial_id": row.get("trial_id"),
                    "local_score": _score(row.get("local_score")),
                    "lb_score": _score(row.get("kaggle_lb_score"), row.get("publicScore")),
                    "objective": "maximize",
                    "source": str(path.as_posix()),
                }
            )
    return rows


def _submission_log_rows(competition: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(competition_submissions_dir(competition) / "submission_log.jsonl"):
        rows.append(
            {
                "trial_id": row.get("trial_id"),
                "local_score": _score(row.get("cv_score"), row.get("local_score")),
                "lb_score": _score(row.get("submitted_lb_score"), row.get("lb_score")),
                "objective": row.get("objective") or "maximize",
                "source": "submission_log",
            }
        )
    return rows


def _trial_submission_rows(competition: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trial_path in sorted((paths.project_root() / "experiments" / competition).glob("trial_*")):
        trial_id = trial_path.name
        metrics = _load_json(trial_path / "metrics.json")
        run = _load_json(trial_path / "submission_run.json")
        score = _score(
            run.get("submitted_lb_score"),
            run.get("lb_score"),
            (run.get("recorded_submission") or {}).get("submitted_lb_score")
            if isinstance(run.get("recorded_submission"), dict)
            else None,
            _parse_submitted_lb_from_markdown(trial_path / "submission_result.md"),
        )
        if score is None:
            continue
        rows.append(
            {
                "trial_id": trial_id,
                "local_score": _score(metrics.get("cv_score"), metrics.get("local_score")),
                "lb_score": score,
                "objective": metrics.get("objective") or run.get("objective") or "maximize",
                "source": str(trial_path.as_posix()),
            }
        )
    return rows


def _latest_prior_user_insight_context(
    competition: str,
    axis: str,
    *,
    insight_id: str | None = None,
) -> dict[str, Any] | None:
    base = paths.project_root() / "experiments" / competition
    contexts: list[dict[str, Any]] = []
    for path in sorted(base.glob("trial_*/continuation_context.json")):
        context = _load_json(path)
        decision = context.get("decision_context") if isinstance(context.get("decision_context"), dict) else {}
        override = decision.get("user_insight_override") if isinstance(decision.get("user_insight_override"), dict) else {}
        same_insight = not insight_id or not override.get("insight_id") or override.get("insight_id") == insight_id
        if override.get("active_axis") == axis and override.get("status") == "active" and same_insight:
            contexts.append(override)
    return contexts[-1] if contexts else None


def mark_user_insight_applied(competition: str, trial_id: str, facts: dict[str, Any]) -> dict[str, Any] | None:
    record = _insight_for_target_trial(competition, trial_id)
    if not record:
        return None
    axis = str(record.get("axis") or "")
    actual_axis = str(facts.get("primary_change_axis") or "")
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    contract = _verification_contract(interpretation, axis)
    base_facts = _load_base_execution_facts(competition, record)
    verification = _evaluate_verification_contract(
        contract,
        phase="execution",
        candidate=facts,
        base=base_facts,
    )
    applied = verification["passed"]
    applied_trials = list(record.get("applied_trials") or [])
    if trial_id not in applied_trials and applied:
        applied_trials.append(trial_id)
    # evaluate_user_insight_submission runs before this in the real pipeline and
    # may already have moved the record to a terminal status ("completed" /
    # "exhausted") for this same trial. Record the execution-level check as
    # supplementary evidence without downgrading that terminal status back to
    # "applied"/"application_mismatch".
    already_terminal = record.get("status") in _TERMINAL_INSIGHT_STATUSES
    status = record.get("status") if already_terminal else ("applied" if applied else "application_mismatch")
    return update_user_insight_record(
        competition,
        str(record["insight_id"]),
        status=status,
        applied_trials=applied_trials,
        application_check={
            "trial_id": trial_id,
            "expected_axis": axis,
            "actual_axis": actual_axis,
            "applied": applied,
            "verification": verification,
        },
    )


def evaluate_user_insight_submission(
    competition: str,
    trial_id: str,
    submitted_lb_score: float | None,
    *,
    objective: str = "maximize",
) -> dict[str, Any] | None:
    record = _insight_for_target_trial(competition, trial_id)
    if not record or submitted_lb_score is None:
        return record
    baseline = _score(record.get("baseline_lb_score"))
    improved = _is_better(_score(submitted_lb_score), baseline, objective) if baseline is not None else None
    attempt = int(record.get("attempt") or 0)
    status = "completed" if improved else ("exhausted" if attempt >= MAX_AXIS_NO_IMPROVE_ATTEMPTS else "evaluated")
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    verification = _evaluate_verification_contract(
        _verification_contract(interpretation, str(record.get("axis") or "")),
        phase="submission",
        candidate={"result": {"submitted_lb_score": submitted_lb_score}},
        base={},
    )
    return update_user_insight_record(
        competition,
        str(record["insight_id"]),
        status=status,
        result={
            "trial_id": trial_id,
            "baseline_lb_score": baseline,
            "submitted_lb_score": submitted_lb_score,
            "objective": objective,
            "improved": improved,
            "verification": verification,
        },
    )


def validate_user_insight_code_result(
    competition: str,
    trial_id: str,
    coding_result: dict[str, Any],
) -> list[str]:
    if coding_result.get("status") != "completed":
        return []
    record = _insight_for_target_trial(competition, trial_id)
    if not record:
        return []
    axis = str(record.get("axis") or "")
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    contract = _verification_contract(interpretation, axis)
    verification = _evaluate_verification_contract(
        contract,
        phase="code",
        candidate={"serialized": json.dumps(coding_result, ensure_ascii=False).casefold()},
        base={},
    )
    if verification["passed"]:
        return []
    return [
        f"user_insight_not_implemented:{axis}:{rule_id}"
        for rule_id in verification["failed_rule_ids"]
    ]


def _insight_for_target_trial(competition: str, trial_id: str) -> dict[str, Any] | None:
    rows = _read_jsonl(competition_memory_dir(competition) / "user_insights.jsonl")
    matches = [
        row
        for row in rows
        if insight_target_trial(row) == trial_id and _is_open_for_trial(row, trial_id)
    ]
    return matches[-1] if matches else None


def _is_open_for_trial(row: dict[str, Any], trial_id: str) -> bool:
    """Whether this insight record should still be matched for `trial_id`.

    A non-terminal record is always open. A terminal one (completed/exhausted)
    is only open here if `trial_id` is the very trial whose submission just
    closed it out (evaluate_user_insight_submission runs before
    mark_user_insight_applied in the real pipeline, so the record can already
    be terminal by the time the execution-level check looks it up for that
    same trial). Any other terminal record is a finished, unrelated insight
    whose stale target_trial must not be resurrected for a later trial.
    """
    if row.get("status") not in _TERMINAL_INSIGHT_STATUSES:
        return True
    result = row.get("result") if isinstance(row.get("result"), dict) else {}
    return result.get("trial_id") == trial_id


def user_insight_target_trial_ids(competition: str) -> set[str]:
    """Return trials that were planned from an active or completed user insight."""

    rows = _read_jsonl(competition_memory_dir(competition) / "user_insights.jsonl")
    return {
        str(insight_target_trial(row))
        for row in rows
        if insight_target_trial(row) and row.get("status") != "superseded"
    }


def user_insight_trial_records(competition: str) -> dict[str, dict[str, Any]]:
    """Return display-safe insight trace metadata keyed by target trial."""
    records: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(competition_memory_dir(competition) / "user_insights.jsonl"):
        target_trial = str(insight_target_trial(row) or "")
        if not target_trial or row.get("status") == "superseded":
            continue
        records[target_trial] = {
            "insight_id": str(row.get("insight_id") or ""),
            "source_trial_id": str(row.get("source_trial_id") or ""),
            "target_trial": target_trial,
            "status": str(row.get("status") or "pending"),
            "axis": str(row.get("axis") or ""),
            "applied_trials": list(row.get("applied_trials") or []),
            "application_check": row.get("application_check") if isinstance(row.get("application_check"), dict) else {},
        }
    return records


def _default_verification_contract(axis: str) -> dict[str, Any]:
    """Return phase-aware checks without coupling validation to one user example."""

    common_axis_rule = {
        "id": "planned_axis_executed",
        "phase": "execution",
        "field": "primary_change_axis",
        "operator": "equals",
        "value": strategy_for_axis(axis),
    }
    contracts: dict[str, dict[str, Any]] = {
        "model_ensemble": {
            "expected_changes": ["model"],
            "protected_components": ["features", "validation", "submission"],
            "rules": [
                {
                    "id": "model_change_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": ENSEMBLE_ESTIMATOR_MARKERS,
                },
                common_axis_rule,
                {
                    "id": "executed_model_is_ensemble",
                    "phase": "execution",
                    "field": "model.estimator",
                    "operator": "contains_any",
                    "values": ENSEMBLE_ESTIMATOR_MARKERS,
                },
                {
                    "id": "ensemble_has_multiple_members",
                    "phase": "execution",
                    "field": "model",
                    "operator": "min_ensemble_size",
                    "value": 2,
                },
            ],
        },
        "model_family": {
            "expected_changes": ["model"],
            "protected_components": ["features", "validation", "submission"],
            "rules": [
                {
                    "id": "model_delta_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": ["classifier(", "regressor(", "model =", "estimator="],
                },
                {
                    "id": "model_definition_changed",
                    "phase": "execution",
                    "field": "model",
                    "operator": "changed_from_base",
                },
                common_axis_rule,
            ],
        },
        "feature_engineering": {
            "expected_changes": ["features", "preprocessing"],
            "protected_components": ["validation", "submission"],
            "rules": [
                {
                    "id": "feature_delta_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": ["feature", "derive", "transform", "assign(", "column"],
                },
                {
                    "id": "feature_definition_changed",
                    "phase": "execution",
                    "field": "features",
                    "operator": "changed_from_base",
                },
                common_axis_rule,
            ],
        },
        "validation_review": {
            "expected_changes": ["validation"],
            "protected_components": ["submission"],
            "rules": [
                {
                    "id": "validation_delta_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": ["train_test_split", "cross_val", "kfold", "test_size", "stratify", "groupkfold"],
                },
                {
                    "id": "validation_configuration_changed",
                    "phase": "execution",
                    "field": "validation",
                    "operator": "changed_from_base",
                },
                common_axis_rule,
            ],
        },
        "preprocessing": {
            "expected_changes": ["preprocessing"],
            "protected_components": ["validation", "submission"],
            "rules": [
                {
                    "id": "preprocessing_delta_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": ["imputer", "encoder", "scaler", "preprocess", "transform"],
                },
                {
                    "id": "preprocessing_changed",
                    "phase": "execution",
                    "field": "preprocessing",
                    "operator": "changed_from_base",
                },
                common_axis_rule,
            ],
        },
        "hyperparameter_tuning": {
            "expected_changes": ["model"],
            "protected_components": ["features", "validation", "submission"],
            "rules": [
                {
                    "id": "parameter_delta_present_in_code",
                    "phase": "code",
                    "field": "serialized",
                    "operator": "contains_any",
                    "values": [
                        "max_depth",
                        "learning_rate",
                        "n_estimators",
                        "regularization",
                        "solver",
                        "penalty",
                    ],
                },
                {
                    "id": "model_parameters_changed",
                    "phase": "execution",
                    "field": "model.parameters",
                    "operator": "changed_from_base",
                },
                common_axis_rule,
            ],
        },
        "submission_strategy": {
            "expected_changes": ["submission"],
            "protected_components": [],
            "rules": [
                common_axis_rule,
                {
                    "id": "submission_evidence_recorded",
                    "phase": "submission",
                    "field": "result.submitted_lb_score",
                    "operator": "recorded",
                },
            ],
        },
        "execution_environment": {
            "expected_changes": ["execution_environment"],
            "protected_components": ["model.estimator", "model.parameters", "features", "preprocessing", "validation", "submission"],
            "rules": [common_axis_rule, {"id":"execution_environment_recorded","phase":"execution","field":"execution_environment","operator":"recorded"}],
        },
        "user_insight": {
            "expected_changes": ["planner_defined_delta"],
            "protected_components": [],
            "rules": [common_axis_rule],
        },
    }
    return contracts.get(axis, contracts["user_insight"])


def _verification_contract(interpretation: dict[str, Any], axis: str) -> dict[str, Any]:
    contract = interpretation.get("verification_contract")
    default = _default_verification_contract(axis)
    result=default if not isinstance(contract,dict) or not isinstance(contract.get('rules'),list) else _refresh_builtin_rule_values(contract,default)
    if is_environment_axis(axis):
        result={**result,'rules':list(result['rules'])+[{'id':'requested_environment_used','phase':'execution','field':'execution_environment','operator':'requested_environment','value':interpretation.get('execution_request') or {}}]}
    return result


def _refresh_builtin_rule_values(contract: dict[str, Any], default: dict[str, Any]) -> dict[str, Any]:
    """Re-sync a stored contract's built-in rules with the current defaults.

    Contracts are snapshotted onto the insight record when it is created, so
    an insight written before a rule was improved keeps verifying against the
    old rule forever. That is how a valid BaggingRegressor ensemble kept
    failing verification even after the marker list was fixed. Recognized
    rules (matched by id) get their current values/operator back; anything the
    interpretation added or customized beyond that is preserved as-is.
    """
    default_rules = {
        str(rule.get("id")): rule
        for rule in default.get("rules", [])
        if isinstance(rule, dict) and rule.get("id")
    }
    refreshed: list[Any] = []
    for rule in contract.get("rules", []):
        current = default_rules.get(str(rule.get("id"))) if isinstance(rule, dict) else None
        if current is None:
            refreshed.append(rule)
            continue
        merged = dict(rule)
        merged["operator"] = current.get("operator", merged.get("operator"))
        merged["field"] = current.get("field", merged.get("field"))
        for key in ("values", "value"):
            merged.pop(key, None)
            if key in current:
                merged[key] = current[key]
        refreshed.append(merged)
    return {**contract, "rules": refreshed}


def _evaluate_verification_contract(
    contract: dict[str, Any],
    *,
    phase: str,
    candidate: dict[str, Any],
    base: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    failed: list[str] = []
    for raw_rule in contract.get("rules", []):
        if not isinstance(raw_rule, dict) or raw_rule.get("phase") != phase:
            continue
        rule_id = str(raw_rule.get("id") or "unnamed_rule")
        actual = _nested_value(candidate, str(raw_rule.get("field") or ""))
        reference = _nested_value(base, str(raw_rule.get("field") or ""))
        passed = _evaluate_rule(raw_rule, actual, reference)
        checks.append(
            {
                "rule_id": rule_id,
                "field": raw_rule.get("field"),
                "operator": raw_rule.get("operator"),
                "passed": passed,
                "actual": actual,
                "reference": reference if raw_rule.get("operator") == "changed_from_base" else None,
            }
        )
        if not passed:
            failed.append(rule_id)
    if phase == "execution":
        for component in contract.get("protected_components", []):
            field = {
                "submission_format": "submission",
                "validated_pipeline_until_evidence_supports_change": "",
            }.get(str(component), str(component))
            if not field:
                continue
            actual = _nested_value(candidate, field)
            reference = _nested_value(base, field)
            if reference in (None, "", [], {}):
                continue
            rule_id = f"protected_component_unchanged:{component}"
            passed = actual == reference
            checks.append(
                {
                    "rule_id": rule_id,
                    "field": field,
                    "operator": "unchanged_from_base",
                    "passed": passed,
                    "actual": actual,
                    "reference": reference,
                }
            )
            if not passed:
                failed.append(rule_id)
    return {
        "phase": phase,
        "passed": not failed,
        "failed_rule_ids": failed,
        "checks": checks,
        "deferred_phases": sorted(
            {
                str(rule.get("phase"))
                for rule in contract.get("rules", [])
                if isinstance(rule, dict) and rule.get("phase") not in {None, phase}
            }
        ),
    }


def _evaluate_rule(rule: dict[str, Any], actual: Any, reference: Any) -> bool:
    operator = str(rule.get("operator") or "")
    if operator=='requested_environment':
        from .insight_requests import device_matches
        request=rule.get('value') or {}
        environment=(actual or {}).get(request.get('phase','training')) if isinstance(actual,dict) else None
        return bool(request.get('researcher_requested')) and device_matches(environment,request)
    if operator == "equals":
        if rule.get("field") == "primary_change_axis":
            return _canonical_axis_name(actual) == _canonical_axis_name(rule.get("value"))
        return actual == rule.get("value")
    if operator == "contains_any":
        text = json.dumps(actual, ensure_ascii=False).casefold()
        return any(str(value).casefold() in text for value in rule.get("values", []))
    if operator == "min_items":
        return isinstance(actual, (list, tuple, set, dict)) and len(actual) >= int(rule.get("value") or 0)
    if operator == "min_ensemble_size":
        return _ensemble_size(actual) >= int(rule.get("value") or 0)
    if operator == "changed_from_base":
        return actual not in (None, "", [], {}) and reference not in (None, "", [], {}) and actual != reference
    if operator == "recorded":
        return actual not in (None, "", [], {})
    return False


def _ensemble_size(model: Any) -> int:
    """Count ensemble members across the two shapes sklearn ensembles take.

    Heterogeneous ensembles (Voting/Stacking) list their members explicitly,
    while homogeneous ones (Bagging/AdaBoost) express the same thing as an
    n_estimators count. Checking only for a members list rejected the latter,
    so a valid BaggingRegressor(n_estimators=15) looked like a 0-member
    ensemble.
    """
    if not isinstance(model, dict):
        return 0
    members = model.get("members")
    if isinstance(members, (list, tuple, set, dict)) and members:
        return len(members)
    parameters = model.get("parameters") if isinstance(model.get("parameters"), dict) else {}
    for key in ("n_estimators", "n_members"):
        for source in (model, parameters):
            raw = source.get(key)
            if raw is None:
                continue
            try:
                return int(str(raw).strip().strip("'\""))
            except (TypeError, ValueError):
                continue
    return 0


def _canonical_axis_name(value: Any) -> str:
    name = str(value or "").strip()
    # Trial plans may add a concrete implementation after the high-level axis
    # (for example, `preprocessing:robust_scaler_numeric`). The verification
    # contract checks the high-level axis, so that detail is not a mismatch.
    primary, separator, _ = name.partition(":")
    if separator and primary in AXIS_KEYWORDS:
        name = primary
    strategy_aliases = {
        strategy_for_axis(axis): axis
        for axis in [*AXIS_KEYWORDS, "user_insight"]
    }
    return strategy_aliases.get(name, name)


def _nested_value(value: dict[str, Any], dotted_path: str) -> Any:
    current: Any = value
    for part in dotted_path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _load_base_execution_facts(competition: str, record: dict[str, Any]) -> dict[str, Any]:
    base_trial_id = str(record.get("base_trial_id") or "")
    if not base_trial_id:
        return {}
    return _load_json(
        paths.project_root()
        / "experiments"
        / competition
        / base_trial_id
        / "internal"
        / "executed_trial_facts.json"
    )


def _next_trial_id(trial_id: str) -> str | None:
    match = re.fullmatch(r"trial_(\d+)", trial_id)
    if not match:
        return None
    return f"trial_{int(match.group(1)) + 1:03d}"


def _model_change_intent(axis, text):
    from .model_change_request import model_request
    request = model_request(text) if axis == 'model_family' else None
    return {'model_request': request} if request else {}


def _interpretation(
    axis: str,
    text: str,
    *,
    confidence: float,
    source: str,
    matched: list[str],
) -> dict[str, Any]:
    intents = {
        "execution_environment": {
            "change": "Change only the researcher-requested execution device/platform. Verify availability before training and record the actual device/host.",
            "keep_unchanged": ["model_method", "features", "preprocessing", "validation", "optimizer", "batch_size", "epochs", "precision"],
            "verification": "Measured device/platform must satisfy the requested target. Unavailable targets require a clear stop, not a silent fallback.",
        },
        "model_ensemble": {
            "change": "Build a 2-3 member ensemble using diverse model families or calibrated variants.",
            "keep_unchanged": ["features", "validation", "submission_format"],
            "verification": "The executed estimator must be an ensemble with at least two members.",
        },
        "validation_review": {
            "change": "Audit or revise validation while keeping unrelated pipeline stages fixed.",
            "keep_unchanged": ["submission_format"],
            "verification": "Validation configuration must differ and be recorded.",
        },
        "feature_engineering": {
            "change": "Add or revise the feature logic named by the user.",
            "keep_unchanged": ["validation", "submission_format"],
            "verification": "Executed feature metadata must record the new feature logic.",
        },
        "preprocessing": {
            "change": "Change the requested preprocessing step while preserving unrelated stages.",
            "keep_unchanged": ["validation", "submission_format"],
            "verification": "Executed preprocessing metadata must differ from the base trial.",
        },
        "hyperparameter_tuning": {
            "change": "Change only the requested model or training parameters.",
            "keep_unchanged": ["features", "validation", "submission_format"],
            "verification": "Executed model parameters must differ from the base trial.",
        },
        "model_family": {
            "change": "Change the estimator family while preserving features and validation.",
            "keep_unchanged": ["features", "validation", "submission_format"],
            "verification": "Executed estimator must differ from the base estimator.",
        },
        "submission_strategy": {
            "change": "Prioritize submission-score evidence and CV/LB alignment.",
            "keep_unchanged": ["validated_pipeline_until_evidence_supports_change"],
            "verification": "Submission result and comparison baseline must be recorded.",
        },
        "user_insight": {
            "change": text,
            "keep_unchanged": ["validation", "submission_format"],
            "verification": "Planner must convert the free text into one concrete delta.",
        },
    }
    return {
        "axis": axis,
        "confidence": confidence,
        "source": source,
        "matched_keywords": matched,
        "needs_llm": confidence < 0.7,
        "implementation_intent": intents[axis],
        **_model_change_intent(axis, text),
        "verification_contract": _default_verification_contract(axis),
    }


def _interpret_with_low_cost_llm(
    text: str,
    *,
    fallback: dict[str, Any],
    competition: str | None,
    trial_id: str | None,
    client: InsightClient | None,
) -> dict[str, Any]:
    policy = load_policy("model_policy")
    model_selection = resolve_model_for_call(
        "user_insight_interpretation",
        policy=policy,
        model_env_var="RESEARCH_AGENT_INSIGHT_MODEL",
    )
    provider = str(model_selection.get("provider") or "openai")
    model = str(model_selection.get("model"))
    request = {
        "model": model,
        **openai_reasoning_options(model),
        "input": [
            {
                "role": "developer",
                "content": (
                    "Interpret researcher requests. Return JSON with requests:[{axis, request_text, implementation_intent}] for multiple independent changes, or axis for one. "
                    "request_text must be an exact span from the user's text; preserve explicit order, otherwise input order. Separate real requested changes from background, negation, evidence-recording instructions and generic 'continue research' directives. "
                    "Execution environment is researcher-only: never infer a device change merely from hardware availability or the word model/tensor. "
                    "For each request include "
                    "implementation_intent.change, implementation_intent.keep_unchanged, "
                    "implementation_intent.verification, and optionally a verification_contract "
                    "using only phase(code|execution|submission), field, and operators "
                    "(contains_any|changed_from_base|equals|min_items|recorded)."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "user_insight": text,
                        "available_axes": list(AXIS_KEYWORDS) + ["user_insight"],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        "max_output_tokens": 900,
    }
    try:
        active_client = client or create_llm_client(provider)
        response = active_client.create_response(request)
        parsed = _parse_llm_json(response)
        axis = str(parsed.get("axis") or "")
        if isinstance(parsed.get('requests'),list):
            from .insight_requests import environment_request
            requests=[]
            for item in parsed['requests'][:8]:
                if not isinstance(item,dict):return fallback
                request_text=str(item.get('request_text') or '').strip()
                request_axis=str(item.get('axis') or '')
                if not request_text or request_text not in text or request_axis not in {*AXIS_KEYWORDS,'user_insight'}:return fallback
                request=_interpretation(request_axis,request_text,confidence=.8,source='low_cost_llm',matched=[])
                request['request_text']=request_text
                if request_axis=='execution_environment':
                    environment=environment_request(request_text)
                    if not environment:return fallback
                    request['execution_request']=environment
                requests.append(request)
            if not requests or len(requests)<len(fallback.get('requests') or []):return fallback
            result={**requests[0],'request_parser_version':REQUEST_VERSION}
            if len(requests)>1:result['requests']=requests
            axis=result['axis']
        else:
            if len(fallback.get('requests') or [])>1:return fallback
            if axis not in {*AXIS_KEYWORDS, "user_insight"}:return fallback
            if axis=='execution_environment':return fallback  # explicit device requests take the bound rule path
            result = _interpretation(axis, text, confidence=0.8, source="low_cost_llm", matched=[])
        if isinstance(parsed.get("implementation_intent"), dict):
            result["implementation_intent"].update(parsed["implementation_intent"])
        if isinstance(parsed.get("verification_contract"), dict) and isinstance(
            parsed["verification_contract"].get("rules"), list
        ):
            result["verification_contract"] = parsed["verification_contract"]
        result["needs_llm"] = False
        usage = response.get("usage") if isinstance(response, dict) else None
        if competition and trial_id and isinstance(usage, dict):
            result["token_usage"] = log_token_usage(
                competition,
                trial_id,
                provider=provider_log_name(provider),
                model=model,
                call_type="user_insight_interpretation",
                usage=usage,
                request_id=response.get("id"),
            )
        return result
    except Exception as error:
        fallback = dict(fallback)
        fallback["llm_error"] = str(error)
        return fallback


def _parse_llm_json(response: dict[str, Any]) -> dict[str, Any]:
    output = response.get("output") if isinstance(response, dict) else None
    if isinstance(output, list):
        for item in output:
            for content in item.get("content", []) if isinstance(item, dict) else []:
                text = content.get("text") if isinstance(content, dict) else None
                if isinstance(text, str):
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
                    value = json.loads(cleaned)
                    return value if isinstance(value, dict) else {}
    return {}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    from uuid import uuid4
    import os
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        import time
        for retry in range(20):
            try:os.replace(temporary,path);break
            except PermissionError:
                if retry==19:raise
                time.sleep(.01)
    finally:temporary.unlink(missing_ok=True)


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    for row in rows:
        trial_id = str(row.get("trial_id") or "").strip()
        score = _score(row.get("lb_score"))
        if not trial_id or score is None:
            continue
        key = (trial_id, score)
        if key in seen:
            continue
        seen.add(key)
        copy = dict(row)
        copy["trial_id"] = trial_id
        copy["lb_score"] = score
        result.append(copy)
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _parse_submitted_lb_from_markdown(path: Path) -> float | None:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    match = re.search(r"submitted_lb_score:\s*([0-9.]+)", text)
    return _score(match.group(1)) if match else None


def _score(*values: Any) -> float | None:
    for value in values:
        if isinstance(value, bool) or value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _is_better(current: float | None, reference: float | None, objective: str) -> bool:
    if current is None or reference is None:
        return False
    return current < reference if objective == "minimize" else current > reference
