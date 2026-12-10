from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .agents.memory import log_decision, remember_trial
from .agents.result_analyst import diagnose_trial, evaluate_trial
from .agents.review_pack import prepare_review_pack
from .feedback_policy import create_feedback_request, evaluate_feedback_policy
from .paths import competition_memory_dir, experiment_dir, trial_dir
from .state_db_auto import sync_trial_state_after_finish
from .store import load_trial_index, write_text
from .trial_artifacts import organize_trial_artifacts, prepare_trial_execution_facts, read_trial_json
from .trial_decision import write_trial_decision_card
from .trial_decision import load_latest_decision_context
from .trial_memory_card import write_trial_memory_card
from .user_insight_policy import mark_user_insight_applied


def process_workspace_result(competition: str, trial_id: str) -> dict[str, Any]:
    out_dir = trial_dir(competition, trial_id)
    collection = read_trial_json(out_dir, "metrics_collection.json")
    if not collection:
        return _finish(
            out_dir,
            {
                "competition": competition,
                "trial_id": trial_id,
                "status": "blocked",
                "steps": ["metrics_collection_invalid"],
                "issues": ["invalid_or_missing_metrics_collection"],
                "next_action": "collect-workspace-metrics",
            },
        )
    if collection.get("status") != "collected":
        return _finish(
            out_dir,
            {
                "competition": competition,
                "trial_id": trial_id,
                "status": "blocked",
                "steps": ["metrics_collection_not_ready"],
                "issues": ["metrics_collection_not_collected"],
                "next_action": "collect-workspace-metrics",
            },
        )
    if not (out_dir / "metrics.json").is_file():
        return _finish(
            out_dir,
            {
                "competition": competition,
                "trial_id": trial_id,
                "status": "blocked",
                "steps": ["trial_metrics_missing"],
                "issues": ["missing_trial_metrics"],
                "next_action": "collect-workspace-metrics",
            },
        )

    execution_facts = prepare_trial_execution_facts(competition, trial_id)
    mark_user_insight_applied(competition, trial_id, execution_facts)

    existing = next(
        (
            row
            for row in load_trial_index(competition)
            if row.get("competition") == competition and row.get("trial_id") == trial_id
        ),
        None,
    )
    if existing:
        decision_artifacts = _write_decision_memory_cards(competition, trial_id)
        return _finish(
            out_dir,
            {
                "competition": competition,
                "trial_id": trial_id,
                "status": "already_processed",
                "steps": ["duplicate_memory_blocked"],
                "issues": [],
                "memory": existing,
                **decision_artifacts,
                "next_action": "plan-next-experiment",
            },
        )

    evaluation = evaluate_trial(competition, trial_id)
    diagnosis = diagnose_trial(competition, trial_id)
    previous_decision = load_latest_decision_context(competition)
    diagnosis["primary_axis"] = (
        execution_facts.get("primary_change_axis")
        or previous_decision.get("active_axis")
        or diagnosis.get("primary_axis")
    )
    diagnosis["axis_attempt_count"] = int(previous_decision.get("axis_attempt_count") or 0) + 1
    readiness = {
        "execution_profile_ready": collection.get("profile_status") == "ready",
        "workspace_run_completed": collection.get("workspace_run_status") == "completed",
        "metrics_collected": collection.get("status") == "collected",
        "completed_trial_count": len(load_trial_index(competition)) + 1,
        "pending_user_review": _has_pending_user_review(competition),
    }
    human_review = evaluate_feedback_policy(
        competition,
        trial_id,
        diagnosis,
        pipeline_readiness=readiness,
    )
    steps = ["evaluated", "diagnosed"]
    if human_review["timing"] == "defer":
        _queue_deferred_review(competition, trial_id, human_review, diagnosis)
        steps.append("review_deferred")

    memory = remember_trial(competition, trial_id)
    steps.append("remembered")
    decision_artifacts = _write_decision_memory_cards(competition, trial_id)
    steps.append("decision_memory_written")
    review_pack = None
    if human_review["timing"] == "request_now":
        deferred_items = _load_deferred_items(competition)
        review_diagnosis = _merge_deferred_context(diagnosis, deferred_items)
        review_pack = prepare_review_pack(competition, trial_id, review_diagnosis)
        pending_action = create_feedback_request(
            competition,
            trial_id,
            review_diagnosis,
            human_review,
            review_pack=review_pack,
        )
        review_pack["pending_action_id"] = pending_action["action_id"]
        _clear_deferred_review(competition)
        steps.append("review_pack_prepared")
        steps.append("pending_action_created")

    if human_review["timing"] == "request_now":
        status = "awaiting_human_review"
        next_action = "request-user-review"
    elif human_review["timing"] == "defer":
        status = "completed_review_deferred"
        next_action = "plan-next-experiment"
    else:
        status = "completed"
        next_action = "plan-next-experiment"
    result = {
        "competition": competition,
        "trial_id": trial_id,
        "status": status,
        "steps": steps,
        "issues": [],
        "pipeline_readiness": readiness,
        "evaluation": evaluation,
        "diagnosis": diagnosis,
        "human_review": human_review,
        "review_pack": review_pack,
        "memory": memory,
        **decision_artifacts,
        "next_action": next_action,
    }
    return _finish(out_dir, result)


def _finish(out_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    if os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") == "1" and result.get("status") != "blocked":
        previous = read_trial_json(out_dir, "workspace_result_cycle.json").get("trial_knowledge", {})
        if "remembered" in result.get("steps", []) or previous.get("status") in {"pending", "failed"}:
            result["trial_knowledge"] = {"status": "pending"}
        elif previous:
            result["trial_knowledge"] = previous
    if result.get("status") != "blocked":
        from .paper_result_bridge import sync_trial_outcome

        result["paper_knowledge"] = sync_trial_outcome(result["competition"], result["trial_id"])
    _write_result(out_dir, result)
    _maybe_organize_artifacts(result)
    if "artifact_summary" in result or "artifact_issues" in result:
        _write_result(out_dir, result)
    log_decision(
        result["competition"],
        result["trial_id"],
        decision_type="workspace_result_cycle",
        decision=result["status"],
        reason="Workspace result-cycle preconditions and analysis steps were evaluated.",
        evidence={
            "steps": result.get("steps", []),
            "review_timing": result.get("human_review", {}).get("timing"),
            "is_best": result.get("memory", {}).get("is_best"),
            "issues": result.get("issues", []),
        },
        next_action=result["next_action"],
    )
    result["state_db_sync"] = sync_trial_state_after_finish(result["competition"], result["trial_id"])
    if result.get("trial_knowledge", {}).get("status") == "pending":
        from .trial_knowledge import record_trial_observation

        try:
            result["trial_knowledge"] = {"status": record_trial_observation(result["competition"], result["trial_id"])}
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
            result["trial_knowledge"] = {"status": "failed", "reason": str(error)}
    _write_result(out_dir, result)
    return result


def _maybe_organize_artifacts(result: dict[str, Any]) -> None:
    if result.get("status") == "blocked":
        return
    try:
        result["artifact_summary"] = organize_trial_artifacts(result["competition"], result["trial_id"])
    except Exception as error:  # pragma: no cover - defensive, result processing should still be recorded.
        result["artifact_issues"] = [f"artifact_organization_failed:{error}"]


def _write_decision_memory_cards(competition: str, trial_id: str) -> dict[str, Any]:
    decision_card = write_trial_decision_card(competition, trial_id)
    trial_memory_card = write_trial_memory_card(competition, trial_id, decision_card=decision_card)
    return {
        "decision_card": decision_card,
        "trial_memory_card": trial_memory_card,
    }


def _queue_deferred_review(
    competition: str,
    trial_id: str,
    human_review: dict[str, Any],
    diagnosis: dict[str, Any],
) -> None:
    path = competition_memory_dir(competition) / "deferred_review_queue.json"
    queue = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"items": []}
    triggers = _specific_triggers(human_review.get("triggers", []))
    for trigger in triggers:
        existing = next((item for item in queue["items"] if item["trigger"] == trigger), None)
        if existing:
            existing["last_trial"] = trial_id
            existing["occurrences"] += 1
            existing["issues"] = _unique([*existing["issues"], *diagnosis.get("issues", [])])
            existing["questions"] = _unique([*existing["questions"], *diagnosis.get("user_questions", [])])
        else:
            queue["items"].append(
                {
                    "trigger": trigger,
                    "first_trial": trial_id,
                    "last_trial": trial_id,
                    "occurrences": 1,
                    "issues": diagnosis.get("issues", []),
                    "questions": diagnosis.get("user_questions", []),
                }
            )
    write_text(path, json.dumps(queue, ensure_ascii=False, indent=2) + "\n")


def _load_deferred_items(competition: str) -> list[dict[str, Any]]:
    path = competition_memory_dir(competition) / "deferred_review_queue.json"
    if not path.exists():
        return []
    queue = json.loads(path.read_text(encoding="utf-8"))
    return queue.get("items", []) if isinstance(queue, dict) else []


def _merge_deferred_context(
    diagnosis: dict[str, Any],
    deferred_items: list[dict[str, Any]],
) -> dict[str, Any]:
    merged = dict(diagnosis)
    deferred_issues = [issue for item in deferred_items for issue in item.get("issues", [])]
    deferred_questions = [question for item in deferred_items for question in item.get("questions", [])]
    merged["issues"] = _unique([*diagnosis.get("issues", []), *deferred_issues])
    merged["user_questions"] = _unique([*diagnosis.get("user_questions", []), *deferred_questions])
    merged["deferred_review_items"] = deferred_items
    return merged


def _clear_deferred_review(competition: str) -> None:
    path = competition_memory_dir(competition) / "deferred_review_queue.json"
    write_text(path, json.dumps({"items": []}, ensure_ascii=False, indent=2) + "\n")


def _has_pending_user_review(competition: str) -> bool:
    root = experiment_dir(competition)
    if not root.exists():
        return False
    for manifest_path in root.glob("*/review_pack/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(manifest, dict) and manifest.get("status") == "pending_user_feedback":
            return True
    return False


def _specific_triggers(triggers: list[str]) -> list[str]:
    specific = [trigger for trigger in triggers if trigger != "diagnosis_requested_review"]
    return specific or triggers


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _write_result(out_dir: Path, result: dict[str, Any]) -> None:
    write_text(out_dir / "workspace_result_cycle.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = [
        f"# {result['competition']} / {result['trial_id']} Workspace Result Cycle",
        "",
        f"- status: {result['status']}",
        f"- review_timing: {result.get('human_review', {}).get('timing')}",
        f"- remembered: {'remembered' in result['steps']}",
        f"- next_action: {result['next_action']}",
        "",
        "## Steps",
        "",
    ]
    lines.extend(f"- {step}" for step in result["steps"])
    lines.append("")
    write_text(out_dir / "workspace_result_cycle.md", "\n".join(lines))
