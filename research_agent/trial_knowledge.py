"""Derive local graph observations from completed rounds without updating their records."""

import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from urllib.error import URLError

from .agents.code_writer_adapter import OpenAIResponsesClient
from .execution_facts import resolve_trial_plan
from .experiment_qa import _extract_output_text
from .paper_review_bridge import _identifier, review_root
from .paths import project_root, trial_dir
from .policies import DEFAULT_LOW_COST_MODEL, openai_reasoning_options
from .state_db import default_db_path
from .token_cost_policy import estimate_call_cost
from .trial_artifacts import read_trial_json


CHANGE_AREAS = {
    "data_split_cv": "검증 방식", "training_procedure": "학습 방식", "feature_representation": "입력 특징",
    "model_definition": "예측 모델", "model_hyperparameters": "모델 설정", "target_transform": "예측 대상 변환",
    "inference_io": "예측 출력",
}
DIRECTIONS = {"미확인", "동일", "개선", "악화", "비교 제한"}
WRITING_INSTRUCTIONS = """한국어로 실험별 지식 그래프 노드의 문장만 작성하세요.
반드시 JSON 객체의 keep(불리언), title, interpretation, followup(문자열)을 반환하세요.
기록할 만한 판단이 없으면 keep을 false로 하고 문자열은 빈 값으로 두세요.
제목은 3~5어절, 해석과 후속 비교는 각각 짧은 한 문장으로 작성하세요.
측정값, 실험 이름, 회차 번호, 구체적인 모델이나 특징, 원인, 확인되지 않은 성능을 추정하지 마세요.
검증 조건이 바뀌었으면 로컬 성능이 개선 또는 악화됐다고 쓰지 마세요. 중복 제출이면 새 제출 점수는 없습니다.
측정 결과는 앱이 그대로 표시합니다. 해석에는 결과가 다음 판단에 주는 의미와 범위를 쓰세요.
후속 비교에는 필요한 경우 검증할 항목 하나와 고정할 조건을 쓰세요. 성능 향상을 보장하지 마세요."""


def draft_reading(client, comparison):
    """Send only four enumerated fields. Exact scores and identifiers stay local."""
    local, submitted = comparison["score_directions"]
    context = {
        "변경 유형": CHANGE_AREAS.get(comparison["axis"], "기타 변경"),
        "점수 방향": {"로컬": local if local in DIRECTIONS else "미확인",
                  "제출": submitted if submitted in DIRECTIONS else "미확인"},
        "검증 조건 변경": bool(comparison["validation_changed"]),
        "제출 파일 중복": bool(comparison["duplicate"]),
    }
    started = time.monotonic()
    response = client.create_response({"model": DEFAULT_LOW_COST_MODEL, **openai_reasoning_options(DEFAULT_LOW_COST_MODEL), "store": False, "max_output_tokens": 850,
                                       "instructions": WRITING_INSTRUCTIONS, "input": "JSON 입력\n" + json.dumps(context, ensure_ascii=False),
                                       "text": {"format": {"type": "json_object"}}})
    usage = response.get("usage") or {}
    input_detail = usage.get("input_tokens_details") or {}
    cost = estimate_call_cost({"provider": "openai_responses", "model": DEFAULT_LOW_COST_MODEL,
                               "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                               "cached_input_tokens": input_detail.get("cached_tokens"),
                               "cache_write_tokens": input_detail.get("cache_write_tokens"),
                               "service_tier": response.get("service_tier")})
    generation = {"model": response.get("model") or DEFAULT_LOW_COST_MODEL, "usage": usage,
                  "estimated_usd": cost["usd"], "seconds": round(time.monotonic() - started, 2)}
    if response.get("status") != "completed":
        return None, dict(generation, status="incomplete_response")
    try:
        draft = json.loads(response.get("output_text") or _extract_output_text(response))
        if not _valid_draft(draft, validation_changed=context["검증 조건 변경"]):
            raise ValueError("Invalid node draft")
    except (ValueError, TypeError, KeyError):
        return None, dict(generation, status="invalid_response")
    return draft, dict(generation, status="written" if draft["keep"] else "skipped")


def _valid_draft(draft, *, validation_changed):
    fields = {"title", "interpretation", "followup"}
    if not isinstance(draft, dict) or set(draft) != fields | {"keep"} or type(draft["keep"]) is not bool:
        return False
    if any(not isinstance(draft[key], str) or len(draft[key]) > 180 or re.search(r"[\d\r\n<>]", draft[key]) for key in fields):
        return False
    if not draft["keep"]:
        return not any(draft[key].strip() for key in fields)
    if validation_changed and re.search(r"개선|악화|향상|하락|상승|우수", draft["title"]):
        return False
    return (3 <= len(draft["title"].split()) <= 5 and len(draft["title"]) <= 32
            and all(re.search(r"[가-힣]", draft[key]) for key in ("title", "interpretation")))


def _score_rows(competition, trial, baseline):
    database = default_db_path().resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT trial_id, metric, objective, local_score, lb_score
               FROM trial_scores WHERE competition_id = ? AND trial_id IN (?, ?)""",
            (competition, trial, baseline),
        )
        return {row["trial_id"]: dict(row) for row in rows}


def _direction(current, base, field):
    candidate, previous = current.get(field), base.get(field)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (candidate, previous)):
        return "미확인"
    if math.isclose(candidate, previous, rel_tol=0, abs_tol=1e-12):
        return "동일"
    improved = candidate < previous if current["objective"] == "minimize" else candidate > previous
    return "개선" if improved else "악화"


def _validation(metrics):
    if not metrics.get("validation_method") or metrics.get("validation_fraction") is None:
        return None
    return tuple(metrics.get(key) for key in ("validation_method", "validation_fraction", "gap_hours", "order_by", "random_seed"))


def observation_node(competition, trial, *, comparison=None):
    plan = resolve_trial_plan(competition, trial)
    baseline = plan.get("code_base_trial_id") or plan.get("source_trial_id")
    if not baseline or baseline == trial:
        return None
    _identifier(baseline, r"trial_\d+")
    scores = _score_rows(competition, trial, baseline)
    current, base = scores.get(trial), scores.get(baseline)
    if not current or not base or not current["metric"] or current["objective"] not in {"minimize", "maximize"}:
        return None
    if (current["metric"], current["objective"]) != (base["metric"], base["objective"]):
        return None
    out = trial_dir(competition, trial)
    metrics = read_trial_json(out, "metrics.json")
    base_metrics = read_trial_json(trial_dir(competition, baseline), "metrics.json")
    validation, base_validation = _validation(metrics), _validation(base_metrics)
    submission = read_trial_json(out, "submission_run.json")
    duplicate = submission.get("status") == "duplicate_submission"
    local = _direction(current, base, "local_score")
    public = "미확인" if duplicate else _direction(current, base, "lb_score")
    decision = read_trial_json(out, "decision_card.json")
    if validation and base_validation and validation != base_validation and local != "미확인":
        title = "검증 조건 변경"
        intro = "평가 구간이나 분할 조건이 바뀌었습니다. 두 로컬 점수의 차이로 성능 변화를 판단하기 어렵습니다."
        followup = "같은 검증 조건에서 기준과 후보를 다시 비교할 수 있습니다."
    elif duplicate and local == "동일":
        return None
    elif validation and validation == base_validation and {local, public} == {"개선", "악화"}:
        title = "로컬·제출 결과 엇갈림"
        intro = f"기록된 검증 설정이 같은 비교에서 로컬 점수는 {local}됐고, 제출 점수는 {public}됐습니다."
        followup = "평가 구간을 고정한 대조에서 결과가 반복되는지 확인할 수 있습니다."
    elif validation and validation == base_validation and local in {"개선", "악화"} and (
        decision.get("decision") in {"accept", "provisional_accept"} or decision.get("catastrophic_regression") is True
    ):
        title = f"로컬 검증 점수 {local}"
        intro = f"기록된 검증 설정이 같은 비교에서 로컬 점수가 {local}됐습니다."
        followup = "다른 검증 구간에서도 같은 방향인지 확인할 수 있습니다."
    else:
        return None
    if duplicate:
        intro += " 예측 파일이 같아 새 제출 점수는 없습니다."
    elif public == "미확인":
        intro += " 제출 점수의 변화는 확인할 수 없습니다."
    axis = (plan.get("primary_change_axis") or "").partition(":")[0]
    validation_changed = validation != base_validation
    if comparison is not None:
        comparison.update(axis=axis, score_directions=("비교 제한" if validation_changed else local, public),
                          validation_changed=validation_changed, duplicate=duplicate)
    area = CHANGE_AREAS.get(axis)
    rows = [{"label": "비교한 변경 영역", "text": area}] if area else []
    columns, base_columns = metrics.get("feature_columns"), base_metrics.get("feature_columns")
    if isinstance(columns, list) and isinstance(base_columns, list):
        for label, first, second in (("추가된 특징", columns, base_columns), ("제외된 특징", base_columns, columns)):
            changes = [name for name in first if isinstance(name, str) and name not in second]
            if changes:
                rows.append({"label": label, "text": ", ".join(changes[:6])})
    rows.append({"label": "다음 비교 아이디어", "text": followup})
    return {"id": f"observation:{trial}", "type": "experiment_source", "trial_sources": [baseline, trial],
            "target_element": axis, "reading": {"title": title, "intro": intro,
                                                "rows": [(row["label"], row["text"]) for row in rows]}}


def record_trial_observation(competition, trial, *, client=None):
    from .cli_app import save_json_atomic

    _identifier(competition)
    _identifier(trial, r"trial_\d+")
    root = review_root() or (project_root() / "paper_review").resolve()
    path = root / competition / "trial_observations" / f"{trial}.json"
    if path.resolve() != path:
        raise ValueError("Unsafe graph observation path")
    if path.is_file():
        return "already_recorded"
    comparison = {}
    node = observation_node(competition, trial, comparison=comparison)
    if node is None:
        return "no_new_node"
    save_json_atomic(path, node)
    if client is None and os.environ.get("RESEARCH_AGENT_GRAPH_LLM") == "1" and os.environ.get("OPENAI_API_KEY"):
        client = OpenAIResponsesClient(timeout_seconds=20)
    if client is None:
        return "recorded"
    try:
        draft, generation = draft_reading(client, comparison)
    except (RuntimeError, URLError, OSError, ValueError, TypeError) as error:
        draft, generation = None, {"status": "request_failed", "error_type": type(error).__name__}
    node["generation"] = generation
    if draft and draft["keep"]:
        reading = node["reading"]
        reading["title"] = draft["title"].strip()
        # Keep the observed comparison intact and add the model's interpretation separately.
        reading["rows"].insert(-1, ("결과 해석", draft["interpretation"].strip()))
        if not comparison["validation_changed"] and draft["followup"].strip():
            reading["rows"][-1] = ("다음 비교 아이디어", draft["followup"].strip())
    save_json_atomic(path, node)
    if generation["status"] == "skipped":
        return "no_new_node"
    return "recorded"
