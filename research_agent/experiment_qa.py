from __future__ import annotations

import json
import os
import re
import hashlib
import time
from typing import Any, Protocol

from .agents.code_writer_adapter import OpenAIResponsesClient
from .agents.memory import log_token_usage
from .experiment_qa_retrieval import retrieve_experiment_evidence
from .interaction_contract import interaction_contract
from .paths import project_root
from .policies import resolve_model_for_call, openai_reasoning_options


class ResponseClient(Protocol):
    def create_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        ...


def answer_experiment_question(
    competition: str,
    trial_id: str | None,
    question: str,
    *,
    conversation: list[dict[str, Any]] | None = None,
    client: ResponseClient | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    interaction = interaction_contract("experiment_question")
    from .chat_question_context import resolve_question
    clock=time.monotonic()
    context=resolve_question(project_root(),competition,trial_id,question,conversation or [])
    evidence = collect_experiment_evidence(
        competition,
        trial_id,
        question,
        context=context,
    )
    trace={'schema_version':1,'qa_context':context,'retrieval_ms':round((time.monotonic()-clock)*1000),
           'evidence':[{'id':f'E{index}','source':source,'characters':len(text),'sha256':hashlib.sha256(text.encode()).hexdigest()} for index,(source,text) in enumerate(evidence,1)]}
    if not evidence and context['kind']=='experiment':
        return {
            "answer": "질문에 필요한 실행 기록을 이번 조회에서 확보하지 못했습니다. 아직 실행되지 않았거나 기록이 누락됐을 수 있으며, 이것만으로 해당 작업을 하지 않았다고 단정할 수는 없습니다.",
            "mode": "no_evidence",
            "mode_label": "근거 없음",
            "sources": [],
            "warning": None,
            "interaction": interaction,
            'qa_context':context,'qa_trace':trace,'retrieval_status':'insufficient_evidence',
        }

    warning = None
    demo_mode = _truthy_env("RESEARCH_AGENT_CHAT_DEMO_MODE")
    if not demo_mode and use_llm and (client is not None or os.environ.get("OPENAI_API_KEY")):
        try:
            model_selection = resolve_model_for_call(
                "experiment_question",
                model_env_var="RESEARCH_AGENT_CHAT_MODEL",
            )
            model = str(model_selection.get("model"))
            active_client = client or OpenAIResponsesClient()
            response = active_client.create_response(
                _question_payload(
                    model,
                    competition,
                    trial_id,
                    question,
                    evidence,
                    conversation=conversation or [],
                    context=context,
                )
            )
            usage = response.get("usage")
            if isinstance(usage, dict):
                log_token_usage(
                    competition,
                    trial_id,
                    provider="openai",
                    model=str(response.get("model") or model),
                    call_type="experiment_question",
                    usage=usage,
                    request_id=str(response.get("id") or "") or None,
                )
            trace['response_status']=response.get('status','not_reported')
            if response.get('status')=='incomplete':
                reason=(response.get('incomplete_details') or {}).get('reason','unknown')
                raise ValueError('LLM response was incomplete: '+str(reason)+'. A partial answer was not shown as complete.')
            answer = _extract_output_text(response).strip()
            if not answer:raise ValueError("LLM response did not contain text.")
            citations=sorted({int(value) for value in re.findall(r'\[E(\d+)\]',answer)})
            invalid=[value for value in citations if not 1<=value<=len(evidence)]
            if invalid:raise ValueError('Answer cited a source that was not retrieved')
            selected=[evidence[value-1][0] for value in citations]
            # Backward-compatible clients may return a concrete file path instead of E IDs.
            if not selected:
                selected=[source for source,_ in evidence if source in answer or source.replace('\\','/') in answer]
            citation_status='used' if selected else 'not_applicable' if context['kind']=='general' else 'missing'
            if selected:
                answer+='\n\n근거: '+', '.join(f'[E{index+1}] {source.replace(chr(92),"/")}' for index,(source,_) in enumerate(evidence) if source in selected)
            elif evidence and context['kind']!='general':
                warning='답변에 조회 근거의 인용이 누락됐습니다. 실행 사실로 확정하기 전에 기록을 확인하세요.'
            trace.update(answer_ms=round((time.monotonic()-clock)*1000),citation_status=citation_status)
            return {
                "answer": answer,
                "mode": "low_cost_llm",
                "mode_label": {'general':'저비용 LLM · 일반 설명','mixed':'저비용 LLM · 실험 기록과 일반 설명'}.get(context['kind'],'저비용 LLM · 근거 검색'),
                "sources": selected,
                "retrieved_sources":[item[0] for item in evidence],
                "warning": warning,
                "interaction": interaction,
                'qa_context':context,'qa_trace':trace,'usage':usage,'model':str(response.get('model') or model),
            }
        except Exception as error:  # The CLI must remain usable during API/quota outages.
            warning = f"저비용 LLM 호출 실패: {error}"

    if context['kind']=='general':
        answer,selected_sources='일반적인 설명을 생성하려면 LLM 연결이 필요합니다. 현재 로컬 근거 모드에서는 일반 지식 답변을 생성하지 않습니다.',[]
    else:answer, selected_sources = _local_rag_answer(question, evidence)
    return {
        "answer": answer,
        "mode": "demo_local_rag" if demo_mode else "local_evidence",
        "mode_label": "DEMO · 로컬 근거 모드" if demo_mode else "로컬 근거 모드",
        "sources": selected_sources,
        "warning": warning,
        "interaction": interaction,
        'qa_context':context,'qa_trace':trace,'retrieval_status':'available' if evidence else 'insufficient_evidence',
    }


def collect_experiment_evidence(
    competition: str,
    trial_id: str | None,
    question: str = "전체 trial 점수와 실험 기록",
    *, context: dict | None = None,
) -> list[tuple[str, str]]:
    return retrieve_experiment_evidence(project_root(), competition, trial_id, question,context=context)


def _question_payload(
    model: str,
    competition: str,
    trial_id: str | None,
    question: str,
    evidence: list[tuple[str, str]],
    *,
    conversation: list[dict[str, Any]] | None = None,
    context: dict | None = None,
) -> dict[str, Any]:
    evidence_context = "\n\n".join(f"[E{index}] [SOURCE: {path}]\n{text}" for index,(path,text) in enumerate(evidence,1))
    conversation_context = _conversation_context(conversation or [])
    recent_chat = f"\n\n최근 대화:\n{conversation_context}" if conversation_context else ""
    authority_rule = (
        'Measured class_metrics evidence contains actual per-class evaluation, even if SQLite summaries omit it. '
        'State the measured trial ID and use its own label names. Null or absent measurements are unmeasured. '
        'Never interpret differences as improvement across unverified or different evaluation conditions/class definitions. '
        "Evidence rule: code-derived executed_facts and pipeline structure describe what actually ran. "
        "Plan documents describe intent only. For questions about applied changes or completed trials, "
        "do not mention an unverified plan-only parameter unless the user explicitly asks about plans. "
        "If plan and execution conflict, use execution. Do not surface the conflict unless the user asks "
        "about plans, failures, or discrepancies. "
    )
    prompt = (
        authority_rule
        + "한국어로 질문에 직접 답하세요. 결론과 핵심 수치 중심으로 최대 8문장 또는 작은 표로 간결하게 답하세요. 실험에서 실제로 무엇을 했는지는 제공한 근거로만 말하세요. "
        "이 채팅은 읽기 전용입니다. 계획·코드·점수를 변경하거나 학습을 실행할 수 없습니다. 변경 요청은 방법을 설명하고 인사이트 제출로 안내하며, 적용 완료라고 말하지 마세요. "
        "일반적인 ML 개념, 원리, 장단점과 개선 제안은 일반 지식으로 설명할 수 있습니다. "
        "실험 사실과 일반 설명이 섞이면 두 내용을 구분하고, 제안을 이미 실행한 것처럼 말하지 마세요. "
        "질문이 일반 개념이면 문서가 없어도 설명하세요. 인터넷 검색을 수행했다고 말하지 마세요. "
        "실험 질문의 근거가 부족하면 이번 조회에서 확인하지 못한 항목을 구체적으로 밝히세요. 자료 미확보를 미실행의 증거로 해석하지 마세요. "
        "observed_split은 실제 분할 기록입니다. stratify 문자열 유무로 만든 코드 요약보다 우선하세요. "
        "code_snapshot_excerpt.call_flow는 실제 코드에서 추출한 호출 지점입니다. 학습과 검증 전처리 질문에서는 fit/train과 predict 경로가 어떤 변환과 fitted 통계를 공유하는지 이 근거로 확인하세요. 코드에 확인되는 경로를 실행 요약에 같은 문장이 없다는 이유로 미확인 처리하지 마세요. "
        "학습 조건은 measurement_phase=training의 관찰값을 먼저 사용하세요. 구성 단계의 초기 학습률보다 실제 학습 단계의 학습률이 우선하며, epochs와 epoch가 제공되면 에포크 미확인이라고 답하지 마세요. "
        "분할 질문은 샘플을 무작위로 섞었는지 또는 그룹 전체를 분리했는지, 중복 검사, 실제 개수와 seed를 우선 설명하세요. "
        "ratio는 목표 비율이며 실제 비율은 n_train/n_holdout으로 계산합니다. 시나리오 분리를 환자별 분리로 표현하지 마세요. "
        "최근 대화는 후속 질문의 의미를 파악하는 용도로만 사용하고, 사실 근거로 취급하지 마세요. "
        "실험 사실을 설명한 문장에는 실제 사용한 [E1] 형식의 근거 ID를 인용하세요. 제공되지 않은 근거 ID나 파일 경로를 지어내지 마세요. 일반 지식에는 실험 근거를 억지로 인용하지 마세요.\n\n"
        f"실험: {competition}\nUI 선택 회차: {trial_id or '-'}\n질문 해석: {json.dumps(context or {},ensure_ascii=False)}{recent_chat}\n\n현재 질문: {question}\n\n{evidence_context}"
    )
    configured_limit = int(os.environ.get("RESEARCH_AGENT_CHAT_MAX_OUTPUT_TOKENS", "2000"))
    return {"model": model, **openai_reasoning_options(model), "input": prompt, "max_output_tokens": max(300, min(configured_limit, 2000))}


def _extract_output_text(response: dict[str, Any]) -> str:
    if response.get("output_text"):
        return str(response["output_text"])
    parts: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict):
                text = content.get("text") or content.get("output_text")
                if text:
                    parts.append(str(text))
    return "\n".join(parts)


def _local_evidence_answer(question: str, evidence: list[tuple[str, str]]) -> tuple[str, list[str]]:
    terms = {term.lower() for term in re.findall(r"[A-Za-z0-9_.]+|[가-힣]{2,}", question)}
    scored: list[tuple[int, str, str]] = []
    for path, content in evidence:
        for line in content.splitlines():
            line = line.strip()
            if not line or len(line) > 500:
                continue
            score = sum(1 for term in terms if term in line.lower())
            score += 2 if any(key in line.lower() for key in ("local_score", "lb_score", "점수", "목적", "개선축")) else 0
            if score:
                scored.append((score, path, line))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected = scored[:6]
    if not selected:
        return "문서에서 질문과 직접 연결되는 근거를 확인하지 못했습니다.", []
    lines = ["API를 사용하지 않고 로컬 문서에서 확인한 관련 내용입니다:"]
    sources: list[str] = []
    for _, path, line in selected:
        lines.append(f"- {line}")
        if path not in sources:
            sources.append(path)
    lines.append("근거: " + ", ".join(sources))
    return "\n".join(lines), sources


def _local_rag_answer(question: str, evidence: list[tuple[str, str]]) -> tuple[str, list[str]]:
    for source,text in evidence:
        try:payload=json.loads(text)
        except (ValueError,TypeError):continue
        if not isinstance(payload,dict):continue
        if payload.get('evidence_kind')=='observed_split':
            split=payload['split'];lines=[f"{payload['trial_id']}의 실제 검증 분할 기록입니다."]
            for key,label in [('strategy','분할 방식'),('grouping_rule','그룹 기준'),('n_train','학습 샘플'),('n_holdout','검증 샘플'),('seed','seed'),('train_group_count','학습 그룹'),('holdout_group_count','검증 그룹'),('group_overlap','그룹 중복')]:
                if key in split:lines.append(f"- {label}: {split[key]}")
            return '\n'.join(lines)+'\n근거: '+source,[source]
    from .chat_class_metrics import render_local_answer
    measured_answer=render_local_answer(evidence)
    if measured_answer:return measured_answer
    structured = next((content for source, content in evidence if source == "sqlite:trial_summary"), None)
    if structured and _is_score_question(question):
        try:
            payload = json.loads(structured)
        except json.JSONDecodeError:
            payload = {}
        trials = payload.get("trials") if isinstance(payload, dict) else None
        if isinstance(trials, list) and trials:
            return _render_structured_score_answer(trials), ["sqlite:trial_summary"]
    return _local_evidence_answer(question, evidence)


def _render_structured_score_answer(trials: list[dict[str, Any]]) -> str:
    rows = [row for row in trials if isinstance(row, dict)]
    lines = [
        "| trial | 로컬 점수 | 제출 점수 | 베스트 |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {trial} | {local} | {lb} | {best} |".format(
                trial=row.get("trial_id") or "-",
                local=_display_score(row.get("local_score")),
                lb=_display_score(row.get("lb_score")),
                best="Best" if row.get("is_best_lb") else "-",
            )
        )
    scored = [row for row in rows if isinstance(row.get("lb_score"), (int, float))]
    if scored:
        objective = str(scored[0].get("objective") or "maximize").lower()
        best = (min if objective == "minimize" else max)(scored, key=lambda row: float(row["lb_score"]))
        lines.extend(
            [
                "",
                f"제출 점수 기준 베스트는 {best.get('trial_id')}이며 점수는 {_display_score(best.get('lb_score'))}입니다.",
            ]
        )
    lines.extend(["", "근거: sqlite:trial_summary"])
    return "\n".join(lines)


def _display_score(value: Any) -> str:
    return "-" if not isinstance(value, (int, float)) else f"{float(value):.5f}"


def _is_score_question(question: str) -> bool:
    normalized = question.lower()
    return any(term in normalized for term in ("점수", "score", "베스트", "best", "lb", "리더보드"))


def _conversation_context(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for message in messages[-6:]:
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = " ".join(str(message.get("content") or "").split()).strip()
        if not content:
            continue
        label = "사용자" if role == "user" else "에이전트"
        lines.append(f"{label}: {content[:600]}")
    return "\n".join(lines)


def _retrieval_question(question: str, messages: list[dict[str, Any]]) -> str:
    from .experiment_qa_retrieval import _requested_trials
    if _requested_trials(question) or not re.search(r'그럼|그러면|그것|그 회차|that',question,re.I):return question
    if re.search(r'모델|코드|계획|model|code|plan',question,re.I) and not re.search(r'그럼|그러면|그 |그것|that',question,re.I):return question
    for message in reversed(messages[-6:]):
        if str(message.get("role") or "").lower() != "user":
            continue
        previous = " ".join(str(message.get("content") or "").split()).strip()
        if previous:
            return f"{previous[:300]}\n{question}"
    return question


def _truthy_env(name: str) -> bool:
    return str(os.environ.get(name) or "").strip().lower() in {"1", "true", "yes", "on"}
