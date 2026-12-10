"""Read-only experiment context and review reports for the optional paper service."""
from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from html import escape
from pathlib import Path
from urllib.parse import urlencode

from . import simple_yaml
from .paths import project_root


def review_root() -> Path | None:
    configured = os.environ.get("RESEARCH_AGENT_PAPER_REVIEW_ROOT", "").strip()
    return Path(configured).expanduser().resolve() if configured else None


def _identifier(value: str, pattern: str = r"[a-zA-Z0-9_-]+") -> str:
    if not re.fullmatch(pattern, value):
        raise ValueError("잘못된 실험 또는 요청 식별자입니다.")
    return value


def _fingerprint(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def experiment_facts(
    competition: str, *, baseline_trial: str | None = None, root: Path | None = None,
) -> dict:
    """Read recorded facts without synchronizing or writing experiment state."""
    competition = _identifier(competition)
    root = root if root is not None else project_root()
    state_file = root / "competitions" / competition / "state.yaml"
    state = simple_yaml.load(state_file)
    if not isinstance(state, dict):
        raise ValueError("실험 상태 기록을 읽을 수 없습니다.")
    current = state["current_state"]
    active_trial = current.get("active_trial")
    trial = _identifier(str(baseline_trial or active_trial or ""), r"trial_\d+")
    metadata = state["competition"]
    trial_dir = root / "experiments" / competition / trial
    metrics = json.loads((trial_dir / "metrics.json").read_text(encoding="utf-8-sig"))
    if metrics.get("metric", "").casefold() != metadata["metric"].casefold():
        raise ValueError("비교 기준 회차의 평가 지표가 대회 기록과 다릅니다.")
    direction = {"minimize": "min", "maximize": "max"}.get(metadata.get("objective"))
    if not direction or metrics.get("objective") != metadata.get("objective"):
        raise ValueError("비교 기준 회차의 평가 방향을 확인할 수 없습니다.")
    detail = {
        key: metrics[key] for key in (
            "validation_method", "validation_fraction", "order_by", "split",
            "model_type", "model_params", "feature_columns", "training_procedure",
            "target_transform", "random_seed", "value", "cv_score", "lb_score",
        ) if key in metrics
    }
    code_snapshot = trial_dir / "internal" / "code_snapshot"
    code_hashes = {
        path.relative_to(code_snapshot).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(code_snapshot.rglob("*.py"))
        if path.is_file() and path.resolve().is_relative_to(code_snapshot.resolve())
    }
    return {
        "competition": competition,
        "active_trial": active_trial,
        "baseline_trial": trial,
        "best_submission": current.get("best_trial"),
        "focus": state.get("strategy", {}).get("current_focus"),
        "consecutive_failures": current.get("consecutive_failures"),
        "validation_suspected": current.get("validation_suspected"),
        "metric": metadata["metric"],
        "metric_direction": direction,
        "trial_conditions": detail,
        "recorded_metrics_sha256": _fingerprint(metrics),
        "recorded_code_sha256": code_hashes,
    }


def paper_context_reader(
    competition: str, declared: dict, *, baseline_trial: str | None = None,
    root: Path | None = None,
):
    """Build the same spec for start and the runtime's fresh-context callback."""
    frozen = deepcopy(declared)
    experiment_id = frozen.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("명시적인 실험 ID가 필요합니다.")

    def read(key: str) -> dict:
        if key != experiment_id:
            raise ValueError("요청에 연결된 실험 ID가 다릅니다.")
        facts = experiment_facts(competition, baseline_trial=baseline_trial, root=root)
        # Display-only changes do not alter the evidence or approval scope.
        bound = {key: value for key, value in facts.items()
                 if key not in {"active_trial", "best_submission", "consecutive_failures"}}
        spec = deepcopy(frozen)
        spec.update(require_current_context=True, metric=facts["metric"],
                    metric_direction=facts["metric_direction"])
        baseline = _fingerprint([facts["recorded_metrics_sha256"], facts["recorded_code_sha256"]])
        spec["axis"]["baseline_revision"] = facts["baseline_trial"] + ":" + baseline
        spec["axis"]["experiment_revision"] = _fingerprint(bound)
        spec["execution_conditions"]["app_snapshot"] = bound
        return spec

    return read


_STATUS_GUIDANCE = {
    "ready": ("진행 준비", "요청에 기록된 실험 조건과 진행 내역을 확인할 수 있습니다."),
    "running": ("처리 중", "보고서에서 현재 처리 단계를 확인할 수 있습니다."),
    "paused": ("일시 중단", "완료된 단계와 남은 단계를 확인하세요."),
    "needs_context": ("실험 정보 필요", "보고서에서 빠진 실험 조건을 확인하세요."),
    "awaiting_external_approval": ("외부 조사 허가 대기", "검색 범위, 전달 정보와 비용 한도를 확인하세요."),
    "awaiting_review": ("결과 검토 대기", "원문 근거, 변경 전후와 적용 조건을 검토하세요."),
    "needs_budget": ("예산 확인 필요", "기록된 사용량과 비용 한도를 확인하세요."),
    "needs_recheck": ("실험 조건 재확인", "기준이나 조건이 달라졌습니다. 최신 조건으로 질문을 검토하세요."),
    "needs_recovery": ("호출 상태 확인 필요", "추가 호출 전에 이전 호출과 비용 원장을 확인하세요."),
    "needs_input": ("입력 확인 필요", "보고서에 표시된 설정 또는 입력 범위를 확인하세요."),
    "no_sources": ("논문 근거 없음", "후보 검색과 원문 확보 결과를 확인할 수 있습니다."),
    "no_transfer": ("적용 후보 없음", "기존 시도와 적용 조건을 검토한 결과를 확인할 수 있습니다."),
    "insufficient_evidence": ("근거 부족", "판단에 필요한 추가 근거를 확인할 수 있습니다."),
    "completed": ("완료", "근거와 결정 기록을 확인할 수 있습니다."),
    "completed_reused": ("기존 근거 재사용", "이번 질문에 사용한 이전 결과를 확인할 수 있습니다."),
    "held": ("보류", "보류 이유를 확인할 수 있습니다."),
    "rejected": ("기각", "기각 이유를 확인할 수 있습니다."),
    "failed": ("처리 실패", "실패 단계와 기록된 사용량을 확인하세요."),
}


def _report_status(report: str) -> tuple[str, str]:
    lines = report.splitlines()
    status = lines[2].removeprefix("상태: ") if len(lines) > 2 else ""
    return _STATUS_GUIDANCE.get(status, ("상태 기록", "요청 보고서에서 진행 내역을 확인하세요."))


def render_review_page(competition: str, service_root: Path, request_id: str = "", *, desktop_knowledge: bool = False, proposal_id: str = "") -> str:
    from .desktop_view import KNOWLEDGE_PAGE_CSS, knowledge_topic

    competition = _identifier(competition)
    folder = service_root.resolve() / competition / "reports"
    if folder.resolve() != folder:
        raise ValueError("논문 보고서 경로가 실험 공간 밖에 있습니다.")
    facts_text = ""
    try:
        facts = experiment_facts(competition)
        values = (("현재 작업 회차", facts["active_trial"]), ("평가 지표", facts["metric"]),
                  ("최고 제출 회차", (facts["best_submission"] or {}).get("trial_id")))
        facts_text = '<dl class="knowledge-facts">' + "".join(
            f"<div><dt>{label}</dt><dd>{escape(str(value or '미확인'))}</dd></div>" for label, value in values
        ) + "</dl>"
    except (OSError, ValueError, KeyError, TypeError):
        facts_text = "<p>현재 실험 조건을 확인할 수 없습니다.</p>"
    if request_id:
        _identifier(request_id, r"PR-[a-f0-9]{16}")
        path = folder / (request_id + ".md")
        if path.resolve().parent != folder:
            raise ValueError("잘못된 보고서 경로입니다.")
        report = path.read_text(encoding="utf-8")
        status, guidance = _report_status(report)
        body = f'<section class="knowledge-card"><h2>{escape(status)}</h2><p>{escape(guidance)}</p><pre>{escape(report)}</pre></section>'
    else:
        links = []
        paths = [path for path in folder.glob("PR-*.md")
                 if re.fullmatch(r"PR-[a-f0-9]{16}", path.stem) and path.resolve().parent == folder]
        for path in sorted(paths, key=lambda item: item.stat().st_mtime_ns, reverse=True):
            if path.is_file():
                link = "/paper-review?" + urlencode({"competition": competition, "request": path.stem})
                with path.open(encoding="utf-8") as stream:
                    status, _ = _report_status("".join(stream.readline() for _ in range(3)))
                links.append(f'<li><a href="{escape(link)}">{escape(path.stem)}</a> · {escape(status)}</li>')
        history = "<ul>" + "".join(links) + "</ul>" if links else '<p class="knowledge-empty">이 실험의 논문 검토 기록이 아직 없습니다.</p>'
        body = f'<section class="knowledge-card"><h2>논문 검토 기록</h2>{history}</section>'
    back = "/?" + urlencode({"competition": competition})
    index = "/paper-review?" + urlencode({"competition": competition})
    graph_link = ""
    if desktop_knowledge:
        from .desktop_knowledge import graph_url
        from .paper_proposal import render_proposals

        graph_link = f'<a href="{escape(graph_url(competition))}">지식 그래프</a>'
        if not request_id:
            proposal_html = f'<section class="knowledge-card">{render_proposals(competition, proposal_id)}</section>'
            body = proposal_html if proposal_id else proposal_html + body
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>논문 검토</title>
<style>{KNOWLEDGE_PAGE_CSS}</style>
<body class="knowledge-page"><main class="knowledge-shell">
<nav class="knowledge-toolbar" aria-label="논문 검토 이동"><a href="{escape(back)}">실험으로 돌아가기</a><a href="{escape(index)}">논문 요청 목록</a>{graph_link}</nav>
<header class="knowledge-hero"><h1>논문 검토</h1><p class="knowledge-context">{escape(knowledge_topic(competition))}</p>{facts_text}</header>
{body}</main></body></html>"""
