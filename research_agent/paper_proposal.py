"""Local approval boundary between a trial planner and the paper service."""
from __future__ import annotations

import json
import os
import sys
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode

from .paper_review_bridge import _fingerprint, _identifier, experiment_facts, paper_context_reader, review_root
from .paths import experiment_dir, project_root, trial_dir
from .trial_artifacts import read_trial_json, trial_artifact_exists
from .trial_decision import load_latest_decision_context


PROMPT = (
    "Optional literature_need: include only when current experiment records and a feasible local comparison "
    "cannot answer a concrete question that changes the next decision within the existing active axis. "
    "Omit for unverified metrics, leakage, missing data, ordinary tuning or repeated failures alone. "
    "Use kind='external_method_evidence', question, reason, success_criterion, "
    "target={id, description, value}, and fixed=[{id, description, value}, ...]. "
    "Use observed baseline values for one target and at least one fixed element. "
    "This proposes a separate user approval and never authorizes search or execution."
)
# The separate Knowledge search workflow currently accepts this explicit
# policy model. Do not pass the experiment model into that stricter service.
# Display it before approval; experiment planning/training policy is unchanged.
from .paper_runtime_policy import snapshot as paper_policy
PAPER_SERVICE_MODEL = paper_policy().get('model') or 'gpt-5.5'

ACTION_LABELS = {
    "prepare": "기존 지식 확인", "skip": "이번 조사 건너뛰기", "investigate": "외부 조사 승인",
    "approve": "근거와 위키 변경 승인", "hold": "보류", "reject": "기각", "continue": "중단 지점부터 계속",
    "resume": "설정·예산 확인 후 재개", "draft": "다음 실험 검토안 만들기",
    "adopt": "다음 회차에 반영", "keep_plan": "기존 계획으로 계속",
}
ACTIONS = {
    "proposed": ("prepare", "skip"),
    "awaiting_external_approval": ("investigate", "skip"),
    "awaiting_review": ("approve", "hold", "reject"),
    "paused": ("continue",),
    "needs_input": ("resume",),
    "needs_budget": ("resume",),
    "completed": ("draft", "keep_plan"),
}


def available_actions(record):
    if record["status"] == "completed" and record.get("draft"):
        return () if record.get("selection") else ("adopt", "keep_plan")
    if record.get("selection"):
        return ()
    return ACTIONS.get(record["status"], ())


def proposal_path(competition, key):
    root = review_root()
    if root is None:
        raise ValueError("논문 검토 경로를 설정해 주세요.")
    path = root / _identifier(competition) / "proposals" / (_identifier(key, r"LP-[a-f0-9]{24}") + ".json")
    if path.resolve() != path:
        raise ValueError("논문 제안 경로를 확인해 주세요.")
    return path


def pending_proposal(competition, key):
    if not key or os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") != "1":
        return False
    try:
        record = json.loads(proposal_path(competition, key).read_text(encoding="utf-8"))
        if not available_actions(record) and record["status"] != "running":
            return False
        _reader(record)(record["declared"]["experiment_id"])
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        json.dump(record, stream, ensure_ascii=False, indent=2)
    try:
        import time
        for attempt in range(6):
            try:pending.replace(path);break
            except PermissionError:
                if attempt==5:raise
                time.sleep(.02)
    finally:
        pending.unlink(missing_ok=True)


def worker_command(competition, key, action):
    data_root = project_root()
    app_source = Path(os.environ.get("RESEARCH_AGENT_PAPER_APP_SOURCE", str(data_root))).resolve()
    knowledge = Path(os.environ.get("RESEARCH_AGENT_KNOWLEDGE_ROOT", str(app_source.parent / "Research_Agent-Knowledge"))).resolve()
    python = knowledge / ".venv" / "Scripts" / "python.exe"
    if not python.is_file() or not (app_source / "research_agent" / "paper_proposal.py").is_file():
        raise ValueError("Local Knowledge checkout and app source required")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (app_source, knowledge / "src"))))
    return [str(python), "-P", "-m", "research_agent.paper_proposal", competition, key, action], env


def record_worker_error(competition, key, detail=None):
    path = proposal_path(competition, key)
    record = json.loads(path.read_text(encoding="utf-8"))
    _write(path, dict(record, status="needs_recovery", error="서비스 처리 상태와 비용 원장을 확인해 주세요.", worker_error=detail))


def render_proposals(competition, selected):
    base = "/paper-review?"
    if not selected:
        directory = proposal_path(competition, "LP-" + "0" * 24).parent
        rows = []
        for path in sorted(directory.glob("LP-*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                href = base + urlencode({"competition": competition, "proposal": path.stem})
                question = escape(record["declared"]["question"])
                rows.append(f'<li><a href="{escape(href)}">{question}</a></li>')
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return "<h2>에이전트의 논문 조사 제안</h2>" + ("<ul>" + "".join(rows) + "</ul>" if rows else "<p>현재 제안이 없습니다.</p>")

    record = json.loads(proposal_path(competition, selected).read_text(encoding="utf-8"))
    from .paper_review_bridge import _STATUS_GUIDANCE

    status = record["status"]
    label = {"proposed": "조사 제안", "skipped": "건너뜀"}.get(status, _STATUS_GUIDANCE.get(status, (status, ""))[0])
    spec = record["declared"]
    body = f'<h2>{escape(label)}</h2><p>{escape(spec["question"])}</p><p>{escape(spec["problem"])}</p>'
    if record.get("auto_granted"):
        body += "<p>이미 승인하신 비용·모델 범위에 따라 외부 조사를 자동으로 진행했습니다.</p>"
    from .paper_pre_authorization import active as active_pre_authorization
    pre_auth = active_pre_authorization(competition, paper_policy())
    if pre_auth:
        body += (f'<p>비용·모델 범위 사전승인 적용 중 (연구자, {escape(pre_auth["granted_at"])}) · '
                 f'<form method="post" action="/_desktop/paper-action" style="display:inline">'
                 f'<input type="hidden" name="competition" value="{escape(competition)}">'
                 f'<input type="hidden" name="proposal" value="{escape(selected)}">'
                 f'<button name="action" value="revoke_pre_authorization">사전승인 취소</button></form></p>')
    body += f'<p>개선축 {escape(spec["axis"]["current_axis"]["label"])} · 비교 기준 {escape(record["baseline"])}</p>'
    if record.get("request_id"):
        href = base + urlencode({"competition": competition, "request": record["request_id"]})
        body += f'<p><a href="{escape(href)}">근거·단계·토큰·비용 보고서</a></p>'
    if record.get("error"):
        body += f'<p>{escape(record["error"])}</p>'
    if record.get("draft"):
        draft = record["draft"]
        body += "<h3>다음 실험 검토안</h3><p>비교 기준, 변경 전후, 고정 요소와 논문 근거입니다. 기존 계획과 별도로 보관합니다.</p>"
        body += "<pre>" + escape(json.dumps(draft, ensure_ascii=False, indent=2)) + "</pre>"
    if status == "awaiting_external_approval":
        try:
            facts = _reader(record)(spec["experiment_id"])
        except (OSError, ValueError, KeyError, TypeError):
            return body + "<p>현재 회차, 기준 또는 개선축이 달라졌습니다. 최신 상태에서 다시 제안해야 합니다.</p>"
        body += ("<p>아래 실험 정보와 같은 프로젝트에서 조회한 지식 기록, 검색한 공개 논문을 외부 검색 및 OpenAI 분석에 사용합니다. "
                 f"비용 한도는 요청당 {paper_policy()['per_request_krw']}원, 하루 {paper_policy()['daily_krw']}원입니다. 논문 분석 모델: {paper_policy().get('model') or '서비스 연결 확인 필요'} · Reasoning Medium.</p>")
        body += "<details><summary>이번에 전달할 실험 정보</summary><pre>" + escape(json.dumps(facts, ensure_ascii=False, indent=2)) + "</pre></details>"
        if record.get("lookup_scope"):
            body += "<details><summary>외부 처리 범위에 포함된 조회 근거</summary><pre>" + escape(json.dumps(record["lookup_scope"], ensure_ascii=False, indent=2)) + "</pre></details>"
    if record.get("other_experiment_links"):
        body += "<details><summary>다른 실험의 관찰 · 로컬 참고</summary><pre>" + escape(json.dumps(record["other_experiment_links"], ensure_ascii=False, indent=2)) + "</pre></details>"
    if record.get("selection"):
        label = "다음 회차 계획에 채택" if record["selection"] == "adopt" else "기존 계획 유지"
        body += f'<p>{label} · {escape(str(record["planning_trial"]))}</p>'
        if record["selection"] == "adopt":
            body += "<p>실험을 재개하면 기준과 중복 여부를 다시 확인한 뒤 다음 회차 계획서에 반영합니다.</p>"
    if record.get("adoption_error"):
        body += f'<p>{escape(record["adoption_error"])}</p>'
    if record.get("planning_trial"):
        outbox = proposal_path(competition, selected).parent.parent / "outbox"
        receipt_path = outbox / (record["planning_trial"] + ".receipt.json")
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            message = "실험 결과를 논문 지식에 저장했습니다." if receipt["status"] == "synced" else "실험 결과의 지식 저장을 확인해 주세요."
            body += f"<p>{message}</p>"
            if receipt["status"] == "needs_sync":
                body += f'<p>{escape(receipt.get("reason", "저장 원인을 확인해 주세요."))}</p>'
                body += (f'<form method="post" action="/_desktop/paper-action">'
                         f'<input type="hidden" name="competition" value="{escape(competition)}">'
                         f'<input type="hidden" name="proposal" value="{escape(selected)}">'
                         '<button name="action" value="sync_outcome">결과 지식 저장 다시 확인</button></form>')
    for action in available_actions(record):
        consent = ('<label><input type="checkbox" name="consent" value="yes" required> 표시된 외부 처리 범위와 비용 정책에 동의합니다.</label> '
                   if action == "investigate" else "")
        if action == "investigate" and not pre_auth:
            consent += ('<label><input type="checkbox" name="pre_authorize" value="yes"> 이 비용·모델 범위는 '
                        '앞으로 반복 확인 없이 자동 진행 (언제든 취소 가능)</label> ')
        body += (f'<form method="post" action="/_desktop/paper-action">'
                 f'<input type="hidden" name="competition" value="{escape(competition)}">'
                 f'<input type="hidden" name="proposal" value="{escape(selected)}">'
                 f'{consent}<button name="action" value="{action}">{ACTION_LABELS[action]}</button></form>')
    return body


def _scope(need):
    if not isinstance(need, dict) or need.get("kind") != "external_method_evidence":
        return None
    strings = ("question", "reason", "success_criterion")
    if any(not isinstance(need.get(k), str) or not 1 <= len(need[k].strip()) <= 1200 for k in strings):
        return None
    fixed = need.get("fixed")
    if not isinstance(fixed, list) or not 1 <= len(fixed) <= 8:
        return None
    elements = [need.get("target"), *fixed]
    for row in elements:
        if (not isinstance(row, dict) or set(row) != {"id", "description", "value"}
                or not isinstance(row["id"], str) or not row["id"].strip()
                or not isinstance(row["description"], str) or not row["description"].strip()
                or row["value"] is None):
            return None
    if len({row["id"] for row in elements}) != len(elements) or len(json.dumps(elements)) > 6000:
        return None
    return elements


def _live(competition, baseline):
    facts = experiment_facts(competition, baseline_trial=baseline)
    decision = load_latest_decision_context(competition)
    return facts, decision


def propose(competition, context, need):
    if review_root() is None or os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") != "1":
        return None
    elements = _scope(need)
    axis = (context.get("decision_context") or {}).get("active_axis")
    baseline = context.get("code_base_trial_id")
    if not elements or not axis or not baseline or context.get("user_insight_override"):
        return None
    facts, decision = _live(competition, baseline)
    if (facts["validation_suspected"] or not facts["active_trial"]
            or axis != decision.get("active_axis")
            or (decision.get("latest_decision_card") or {}).get("trial_id") != facts["active_trial"]):
        return None
    verification = "Read from saved experiment records; not an independently verified improvement claim."
    observations = [{
        "id": "O-baseline", "statement": json.dumps(facts["trial_conditions"], ensure_ascii=False),
        "provenance": baseline + "/metrics.json", "verification": verification,
    }]
    attempts = decision.get("axis_attempt_history") or []
    for index, attempt in enumerate(attempts[-6:]):
        observations.append({
            "id": f"O-attempt-{index}", "statement": json.dumps(attempt, ensure_ascii=False),
            "provenance": "Current experiment decision record", "verification": verification,
        })
    rejected = decision.get("active_axis_rejected_candidates") or []
    if rejected:
        observations.append({"id": "O-rejected", "statement": json.dumps(rejected, ensure_ascii=False),
                             "provenance": "Rejected candidates for the current axis", "verification": verification})
    declared = {
        "project_name": competition,
        "question": need["question"].strip(),
        "objective": "Find evidence for one controlled change within the current experiment axis.",
        "problem": need["reason"].strip(),
        "success_criterion": need["success_criterion"].strip(),
        "axis": {"current_axis": {"id": axis, "label": axis, "rationale": need["reason"].strip()},
                 "elements": elements, "allowed_targets": [elements[0]["id"]],
                 "fixed_elements": [row["id"] for row in elements[1:]]},
        "observations": observations,
        "constraints": ["Keep the comparison protocol and all other elements fixed.",
                        "Avoid repeating equivalent trials already recorded."],
        "execution_conditions": {"baseline_trial": baseline},
    }
    revision = _fingerprint([facts, decision])
    declared["experiment_id"] = facts["active_trial"] + ":" + revision[:24]
    record = {"competition": competition, "baseline": baseline, "revision": revision, "declared": declared,
              "planning_trial": context.get("trial_id")}
    identity = [competition, revision, axis, elements[0]["id"], " ".join(need["question"].casefold().split())]
    key = "LP-" + _fingerprint(identity)[:24]
    record.update(id=key, status="proposed")
    path = proposal_path(competition, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    except FileExistsError:
        pass
    return key


def _reader(record):
    competition, baseline = record["competition"], record["baseline"]
    reader = paper_context_reader(competition, record["declared"], baseline_trial=baseline)

    def read(key):
        if record.get('origin') == 'researcher':
            from .paper_request_editor import validate_manual_context
            validate_manual_context(record)
        facts, decision = _live(competition, baseline)
        if _fingerprint([facts, decision]) != record["revision"]:
            raise ValueError("현재 회차, 기준 또는 개선축이 달라졌습니다.")
        return reader(key)

    return read


def _adoption_input(record, competition, trial):
    if record["competition"] != competition or record["planning_trial"] != trial:
        raise ValueError("채택한 후보는 지정된 대회와 회차에서만 사용할 수 있습니다.")
    path = trial_dir(competition, trial)
    if any(trial_artifact_exists(path, name) for name in ("metrics.json", "workspace_run.json", "workspace_coding_result.json")):
        raise ValueError("이미 실행이나 코드 작업을 시작한 회차입니다.")
    spec = _reader(record)(record["declared"]["experiment_id"])
    draft = record["draft"]
    if draft["plan"].get("missing_prerequisites") or not draft["source_evidence"]:
        raise ValueError("실험 전제와 원문 근거를 확인한 검토안이 필요합니다.")
    axis = spec["axis"]
    change = draft["declared_change"]
    target = change["target_element"]
    baseline = {element["id"]: element["value"] for element in axis["elements"]}
    fixed = {key: value for key, value in baseline.items() if key != target}
    if (target not in axis["allowed_targets"] or set(change["fixed_element_ids"]) != set(fixed)
            or _fingerprint(change["before"]) != _fingerprint(baseline[target])
            or _fingerprint(change["before"]) == _fingerprint(change["after"])):
        raise ValueError("검토안의 변경 전후 값 또는 고정 요소가 승인 범위와 다릅니다.")
    snapshot = spec["execution_conditions"]["app_snapshot"]
    conditions = snapshot["trial_conditions"]
    protocol = {key: value for key, value in conditions.items() if key not in {"value", "cv_score", "lb_score"}}
    identity = {"axis": axis["current_axis"]["id"], "target": target, "before": change["before"],
                "after": change["after"], "fixed": fixed, "protocol": protocol,
                "metric": spec["metric"], "direction": spec["metric_direction"]}
    signature = _fingerprint([identity, snapshot["recorded_code_sha256"]])
    from .execution_facts import resolve_trial_plan
    from .trial_decision import find_duplicate_candidate

    for previous in experiment_dir(competition).glob("trial_*"):
        if not trial_artifact_exists(previous, "metrics.json"):
            continue
        prior = resolve_trial_plan(competition, previous.name)
        if (prior.get("paper_adoption") or {}).get("comparison_sha256") == signature:
            raise ValueError(f"{previous.name}에서 동일한 변경과 비교 조건을 이미 시험했습니다.")
    change_text = f'{target}: {json.dumps(change["before"], ensure_ascii=False, sort_keys=True)} → {json.dumps(change["after"], ensure_ascii=False, sort_keys=True)}'
    duplicate = find_duplicate_candidate(load_latest_decision_context(competition),
                                         {"primary_change_axis": identity["axis"], "change_details": [change_text],
                                          "plan_title": f"논문 후보 비교 · {target}"})
    if duplicate:
        raise ValueError(f"현재 개선축에서 이미 기각한 후보입니다. {duplicate}")
    return {**identity, "comparison_sha256": signature, "proposal_id": record["id"],
            "request_id": record["request_id"], "baseline_trial": record["baseline"],
            "paper": draft["paper"],
            "evidence": [{"page": row["page"], "evidence_id": row["evidence_id"]} for row in draft["source_evidence"]],
            "plan": draft["plan"], "change_text": change_text}


def selected_adoption(competition, trial, key):
    if not key or os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") != "1":
        return None
    record = json.loads(proposal_path(competition, key).read_text(encoding="utf-8"))
    if record.get("selection") != "adopt":
        return None
    return _adoption_input(record, competition, trial)


def select_candidate(competition, key, action):
    path = proposal_path(competition, key)
    record = json.loads(path.read_text(encoding="utf-8"))
    if action not in {"adopt", "keep_plan"} or action not in available_actions(record):
        return
    try:
        if action == "adopt":
            trial = _identifier(str(record["planning_trial"]), r"trial_\d+")
            current = read_trial_json(trial_dir(competition, trial), "demo_experiment_plan.json")
            if current.get("paper_proposal_id") != key:
                raise ValueError("현재 다음 회차 계획과 연결된 제안이 아닙니다.")
            _adoption_input(record, competition, trial)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        _write(path, dict(record, adoption_error=str(exc)))
        return
    _write(path, dict(record, selection=action, adoption_error=""))


def run(competition, key, action):
    """Called in the Knowledge Python environment, behind a desktop POST."""
    from research_knowledge import paper_service
    from research_knowledge.analysis import OpenAIProvider
    from research_knowledge.paper_budget import PaperBudget, PolicyProvider
    from research_knowledge.service_runtime import ServiceRuntime
    from research_knowledge.store import Store

    path = proposal_path(competition, key)
    record = json.loads(path.read_text(encoding="utf-8"))
    if action not in ACTIONS.get(record["status"], ()):
        return
    if action == "skip":
        _write(path, dict(record, status="skipped"))
        return
    if action in {'resume','continue'}:
        from .paper_run_status import health
        if not health(record)['resumable']:
            return  # Deterministic block; do not replay unchanged input or uncertain calls.
    policy=paper_policy()
    if not policy.get('model'):raise ValueError('논문 서비스의 모델 정책을 확인할 수 없습니다.')
    read = _reader(record)
    try:
        spec = read(record["declared"]["experiment_id"])
    except (OSError, ValueError, KeyError, TypeError):
        _write(path, dict(record, status="needs_recheck"))
        return
    store = Store(path.parent.parent)

    def pulse(**updates):
        from research_knowledge.store import now
        latest=json.loads(path.read_text(encoding='utf-8'))
        latest.update(worker_pid=os.getpid(),worker_updated_at=now(),**updates)
        _write(path,latest)
    def observed_preflight(report):
        latest=json.loads(path.read_text(encoding='utf-8'))
        previous=latest.get('preflight') or {}
        if previous.get('input_sha256')==report.get('input_sha256'):
            report['original_input_bytes']=max(report['original_input_bytes'],previous.get('original_input_bytes',0))
        pulse(preflight=report,diagnostic={'code':report.get('code')})
    def provider(operation):
        from .paper_transport import policy_provider
        model = request["external_grant"]["model"]
        budget=PaperBudget(operation)
        authoritative=budget.report()['policy']
        policy.update({k:authoritative[k] for k in ('per_request_krw','daily_krw')})
        pulse(policy=policy)
        return policy_provider(PolicyProvider,OpenAIProvider(model,max_output_tokens=policy['output_limit'],reasoning_effort='medium'),budget,observed_preflight)

    class DesktopRuntime(ServiceRuntime):
        def execute(self,stage,run):
            pulse(status='running',worker_stage=stage)
            return super().execute(stage,run)
        def provider(self, request):
            from research_knowledge.insights import signature

            if request["data"].get("need_id"):
                project = paper_service.project_store(self.service, request)
                packet = project.get("need_packet", request["data"]["need_id"])
                if any(source.get("origin") == "shared_public_excerpt" for source in packet["sources"]):
                    scope = signature({"sources": packet["sources"], "history": packet["historical_context"]})
                    if (request.get("external_grant") or {}).get("lookup_scope_sha256") != scope:
                        raise paper_service.Pause("awaiting_external_approval", "공용 근거가 포함된 조회 범위를 확인해 주세요.")
            return super().provider(request)

        def step_lookup(self, project, request):
            from .shared_paper_knowledge import add_shared_sources

            result = super().step_lookup(project, request)
            if result.get("next") not in {"assess", "search_prepare"}:
                return result
            packet = project.get("need_packet", result["data"]["need_id"])
            from research_knowledge.context_review import compare

            for source in packet["sources"]:
                for dependency in source.get("dependencies", []):
                    if dependency["kind"] != "experiment_plan_outcome":
                        continue
                    observation = project.get("experiment_plan_outcome", dependency["id"])
                    result["data"]["context"]["evidence_context_reviews"].append({
                        "source_kind": "experiment_plan_outcome", "source_id": observation["id"],
                        "comparison": compare(observation["conditions"], request["spec"]["execution_conditions"],
                                              list(request["spec"]["execution_conditions"])),
                    })
            expanded = add_shared_sources(path.parent.parent.parent, project, packet,query_context=record['declared']['axis']['elements'][0]['value'])
            from .paper_evidence_selection import select_packet
            expanded=select_packet(project,expanded,record['declared']['axis']['elements'][0]['value'])
            eligible=any(s['kind'] in {'paper_claim','paper_evidence'} for s in expanded['sources'])
            result['next']='assess' if eligible else 'search_prepare' 
            if expanded["id"] != packet["id"]:
                result["data"]["need_id"] = expanded["id"]
                result['reason']='질문과 관련된 근거를 선별했습니다.' if eligible else '직접 관련된 기존 근거가 없어 새 논문 탐색을 준비합니다.'
            pulse(retrieval={**expanded.get('retrieval_selection',{}),'shared':expanded.get('shared_retrieval_selection',{})})
            return result

        def step_assess(self, project, request):
            result = super().step_assess(project, request)
            assessment_id = result.get("data", {}).get("need_assessment_id")
            if assessment_id:
                assessment = project.get("need_assessment", assessment_id)
                if assessment["status"] == "needs_context":
                    return self.stop("needs_recheck", "기존 기록에서 현재 실험 조건을 먼저 확인해야 합니다.",
                                     need_assessment_id=assessment_id)
                if assessment["status"] == "needs_local_comparison":
                    return self.stop("no_transfer", "이 질문은 새 논문보다 로컬 대조 실험으로 확인해야 합니다.",
                                     need_assessment_id=assessment_id)
            return result

    # Experimental, opt-in via env var only: see research_knowledge.search_workflow.discover_candidates.
    runtime = DesktopRuntime(store, provider, current_context=read,
        transports={'require_resolvable_pdf': os.environ.get('RESEARCH_KNOWLEDGE_REQUIRE_RESOLVABLE_PDF') == '1'})
    if action == "prepare":
        request = paper_service.start(store, spec, intent=("Researcher literature review request" if record.get('origin')=='researcher' else "Desktop planner literature proposal"), request_key=key)
        record["request_id"] = request["id"]
    else:
        request = paper_service.checked(store, record["request_id"])
        if request["status"] != record["status"]:
            raise ValueError("서비스 상태가 달라졌습니다. 원장과 보고서를 확인해 주세요.")
        if action == "draft":
            card = request["data"].get("review_card")
            if not card or request["data"].get("user_review", {}).get("decision") != "approve":
                return
            from research_knowledge.plan_memory import checked_review

            runtime.check_current_context(request)
            review, plan, _, _ = checked_review(paper_service.project_store(store, request), request["data"]["plan_review_id"])
            if plan["id"] != request["data"]["plan_id"] or review["output"] != card["independent_review"]:
                raise ValueError("검토한 계획과 현재 기록이 다릅니다.")
            draft = {field: card[field] for field in ("paper", "source_evidence", "declared_change", "plan")}
            # The external Knowledge worker owns this record. Keep the rich
            # result when preparing a plan so applying it cannot hide its rationale/costs.
            for field in ('idea','trial_value','excluded_candidates'):
                if field in card:draft[field]=card[field]
            draft.update(baseline=record["baseline"], planning_trial=record["planning_trial"],
                         axis=record["declared"]["axis"]["current_axis"]["id"])
            _write(path, dict(record, draft=draft))
            return
        if action == "investigate":
            model = policy['model']
            request = paper_service.grant_external(store, request["id"], note="Local user approved displayed scope", model=model)
            if record.get('pending_pre_authorize'):
                from .paper_pre_authorization import grant_if_current
                try:
                    grant_if_current(competition, policy, note='연구자가 외부 조사 승인 시 반복 확인 생략을 선택함',
                                     expected_generation=record.get('pending_pre_authorize_generation', -1))
                except (OSError, ValueError):
                    pass  # Fail closed: skip the convenience pre-authorization, never the approved investigate call itself.
        elif action in {"approve", "hold", "reject"}:
            request = paper_service.review(store, request["id"], decision=action, note="Local user decision", runtime=runtime)
        elif action in {"continue", "resume"}:
            request = paper_service.resume(store, request["id"], note="Local user requested resumption")
    pulse(status='running',policy=policy,request_id=request['id'])
    record=json.loads(path.read_text(encoding='utf-8'))
    if action != "prepare" or not request["external_grant"]:
        request = paper_service.advance(store, request["id"], runtime, max_steps=40)
    auto_granted = False
    if request["status"] == "awaiting_external_approval":
        # Reuse an explicit prior researcher decision for the identical cost/model scope.
        # A request that newly pulls in shared public excerpts is a different scope and
        # always falls back to a fresh, explicit approval below.
        from .paper_pre_authorization import active as active_pre_authorization, locked as pre_authorization_locked
        shared_excerpt_scope = False
        if request["data"].get("need_id"):
            project = paper_service.project_store(store, request)
            packet = project.get("need_packet", request["data"]["need_id"])
            shared_excerpt_scope = any(source.get("origin") == "shared_public_excerpt" for source in packet["sources"])
        pre_auth = None
        if not shared_excerpt_scope:
            # Hold the same lock a revoke takes, so a cancel can never lose to an
            # auto-grant that read the (about to be revoked) authorization just before.
            with pre_authorization_locked(competition):
                pre_auth = active_pre_authorization(competition, policy)
                if pre_auth:
                    request = paper_service.grant_external(
                        store, request["id"],
                        note=f"연구자가 {pre_auth['granted_at']}에 사전승인한 비용·모델 범위에 따라 자동 진행",
                        model=policy['model'])
            if pre_auth:
                request = paper_service.advance(store, request["id"], runtime, max_steps=40)
                auto_granted = True
    paper_service.report(store, request["id"], budget=PaperBudget(request["operation_id"]).report())
    if request["status"] == "awaiting_external_approval" and request["data"].get("need_id"):
        project = paper_service.project_store(store, request)
        lookup = project.get("need_packet", request["data"]["need_id"])
        record["lookup_scope"] = {name: lookup[name] for name in ("sources", "historical_context")}
        if not any(source["kind"] in {"paper_claim", "paper_evidence"} and source.get("origin") != "shared_public_excerpt"
                   for source in lookup["sources"]):
            from .shared_paper_knowledge import other_experiment_links

            record["other_experiment_links"] = other_experiment_links(
                path.parent.parent.parent, competition, spec["question"], spec["execution_conditions"])
    # Export whenever the run actually produced something worth knowing, not only when an
    # idea was adopted: a rejected/held plan or a paper that was read but found insufficient
    # still has idea_candidate/literature_note records with real content and a review verdict.
    # Excluded: no_sources (nothing was even read), needs_recovery/needs_recheck (outcome is
    # still uncertain, not actually terminal knowledge yet).
    if record.get('mode')=='autonomous' and request['status'] in {
            'completed','completed_reused','no_transfer','insufficient_evidence','rejected','held','failed'}:
        try:
            from research_knowledge.candidate_lineage import graph
            project=paper_service.project_store(store,request)
            export=graph(project,request['project_id'])
            target=path.parent.parent/'knowledge_graph.json'
            prior=json.loads(target.read_text(encoding='utf-8')) if target.is_file() else {}
            previous=prior.get('graph',prior)
            nodes={item['id']:item for item in previous.get('nodes',[])}
            nodes.update({item['id']:item for item in export.get('nodes',[])})
            edges={json.dumps(item,sort_keys=True,ensure_ascii=False):item for item in previous.get('edges',[])+export.get('edges',[])}
            merged={'competition':competition,'graph':{**export,'nodes':list(nodes.values()),'edges':list(edges.values())}}
            if len(json.dumps(merged,ensure_ascii=False))>4_000_000:raise ValueError('그래프 크기 제한으로 기존 그래프를 유지했습니다.')
            _write(target,merged)
            record['graph_exported']=True
        except (ValueError,OSError,KeyError,TypeError,ImportError) as error:
            record['graph_export_error']=str(error)
    if record.get('mode')=='autonomous' and request['status']=='completed':
        try:
            from .shared_paper_knowledge import promote_completed_idea
            project=paper_service.project_store(store,request)
            promoted=promote_completed_idea(path.parent.parent.parent,competition,project,request)
            if promoted:record['shared_method_id']=promoted['id']
        except (ValueError,OSError,KeyError,TypeError,ImportError) as error:
            record['shared_method_promotion_error']=str(error)
    latest=json.loads(path.read_text(encoding='utf-8'))
    record={**record,**{k:v for k,v in latest.items() if k in {'worker_pid','worker_updated_at','worker_stage','policy','preflight','diagnostic','retrieval'}}}
    from .paper_run_status import reason_code
    if request['status'] in {'needs_input','needs_budget','needs_recheck','failed','needs_recovery'}:
        record['diagnostic']={'code':(record.get('diagnostic') or {}).get('code') or reason_code(request['reason']),'reason':request['reason']}
    record.update(worker_pid=None,worker_stage=request['stage'])
    record.pop('pending_pre_authorize', None)
    record.pop('pending_pre_authorize_generation', None)
    if auto_granted:
        record['auto_granted'] = True
    _write(path, dict(record, status=request["status"], review_card=request['data'].get('review_card'),
                     search_outcomes=request['data'].get('paper_results',[]),
                     selection_reason=(request['data'].get('change_spec') or {}).get('reason')))


if __name__ == "__main__":
    run(*sys.argv[1:])
