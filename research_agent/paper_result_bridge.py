"""Persist local trial outcomes in their original paper-plan knowledge space."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import subprocess
import sys

from .execution_plan_snapshot import load_execution_plan_snapshot
from .paper_proposal import _write, proposal_path, worker_command
from .paper_review_bridge import _fingerprint, _identifier
from .paths import trial_dir
from .trial_artifacts import read_trial_json


def outcome_packet(competition, trial, *, failed=False, reason=""):
    snapshot = load_execution_plan_snapshot(competition, trial)
    if snapshot.get("status") != "finalized":
        return None
    plan = snapshot.get("plan") or {}
    adoption = plan.get("paper_adoption") or {}
    if not adoption.get("request_id") or not adoption.get("proposal_id"):
        return None
    metrics = read_trial_json(trial_dir(competition, trial), "metrics.json")
    numbers = {key: value for key, value in metrics.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) and key in {"value", "cv_score", "lb_score", "validation_accuracy"}}
    if not failed and not numbers:
        raise ValueError("No finite measurement available for the paper outcome")
    facts = read_trial_json(trial_dir(competition, trial), "executed_trial_facts.json")
    conditions = {key: value for key, value in metrics.items() if key not in numbers}
    # Keep the reported configuration even when it differs from the approved plan.
    execution = read_trial_json(trial_dir(competition, trial), "workspace_run.json")
    conditions.update(trial_id=trial, code_base_trial_id=plan.get("code_base_trial_id"),
                      executed_facts={key: value for key, value in facts.items() if key != "scores"},
                      comparison_sha256=adoption["comparison_sha256"],
                      paper_evidence=adoption.get("evidence", []))
    return {"competition": _identifier(competition), "trial_id": _identifier(trial, r"trial_\d+"),
            "adoption": adoption, "snapshot_sha256": _fingerprint(snapshot),
            "execution_sha256": _fingerprint(execution),
            "status": "user_reported_failed" if failed else "user_reported_completed",
            "metrics": {} if failed else numbers, "conditions": conditions,
            "note": reason or f"{trial}의 로컬 측정 결과입니다. 기존 비교와 평가 조건이 같은지 확인해 재사용하세요."}


def sync_trial_outcome(competition, trial, *, failed=False, reason=""):
    if os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") != "1":
        return {"status": "not_enabled"}
    receipt_path = None
    try:
        packet = outcome_packet(competition, trial, failed=failed, reason=reason)
        if packet is None:
            return {"status": "no_paper_plan"}
        key = packet["adoption"]["proposal_id"]
        folder = proposal_path(competition, key).parent.parent
        packet_path = folder / "outbox" / (trial + ".json")
        receipt_path = folder / "outbox" / (trial + ".receipt.json")
        _write(packet_path, packet)
        command, environment = worker_command(competition, key, "unused")
        command = command[:3] + ["research_agent.paper_result_bridge", competition, trial]
        environment["PYTHONIOENCODING"] = "utf-8"
        # The durable packet remains available for a later local replay on failure.
        completed = subprocess.run(command, env=environment, capture_output=True, timeout=60,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if completed.returncode:
            try:
                error = json.loads(completed.stdout.decode("utf-8").splitlines()[-1])
            except (ValueError, IndexError):
                error = {"reason": "Knowledge 결과 작업자를 실행하지 못했습니다. 로컬 서비스 설정을 확인해 주세요."}
            raise ValueError(error["reason"])
        return json.loads(receipt_path.read_text(encoding="utf-8"))
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        error = {"status": "needs_sync", "reason": str(exc)}
        if receipt_path is not None:
            try:
                _write(receipt_path, error)
            except OSError:
                pass  # The result cycle still records the error in its own artifact.
        return error


@contextmanager
def _trial_lock(path):
    # A process-scoped OS lock is released after a worker crash.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.write(b"0")
        stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def import_outcome(competition, trial):
    from research_knowledge import paper_service, plan_memory
    from research_knowledge.candidate_lineage import attach_reported_outcome
    from research_knowledge.round_memory import bind_knowledge, index_project
    from research_knowledge.store import Store
    from research_knowledge.wiki import export_wiki

    competition = _identifier(competition)
    trial = _identifier(trial, r"trial_\d+")
    from .paper_review_bridge import review_root

    root = review_root()
    if root is None:
        raise ValueError("Paper review root required")
    folder = root / competition
    outbox = folder / "outbox"
    if outbox.resolve() != outbox:
        raise ValueError("Unexpected outbox path")
    with _trial_lock(outbox / (trial + ".lock")):
        packet = json.loads((outbox / (trial + ".json")).read_text(encoding="utf-8"))
        current = outcome_packet(competition, trial, failed=packet["status"] == "user_reported_failed", reason=packet["note"])
        if current != packet:
            raise ValueError("Trial facts changed since the result was queued")
        adoption = packet["adoption"]
        proposal = json.loads(proposal_path(competition, adoption["proposal_id"]).read_text(encoding="utf-8"))
        if (proposal.get("selection") != "adopt" or proposal.get("planning_trial") != trial
                or proposal.get("request_id") != adoption["request_id"]):
            raise ValueError("Paper outcome has no matching user adoption")
        service = Store(folder)
        run = paper_service.checked(service, adoption["request_id"])
        if run["status"] != "completed" or run["spec"]["project_name"] != competition:
            raise ValueError("The original paper plan is not approved for this experiment")
        project = paper_service.project_store(service, run)
        plan_id = run["data"]["plan_id"]
        plan_memory.checked_plan(project, plan_id)
        provenance = f"local-trial:{competition}:{trial}:{packet['snapshot_sha256']}:{packet['execution_sha256']}"
        previous = [row for row in project.all("experiment_plan_outcome") if row["provenance"] == provenance]
        if previous:
            outcome = previous[0]
            if any(outcome[field] != packet[field] for field in ("status", "metrics", "conditions", "note")):
                raise ValueError("A different outcome is already stored for this execution")
        else:
            outcome = plan_memory.record_outcome(project, plan_id, status=packet["status"], note=packet["note"],
                metrics=packet["metrics"], conditions=packet["conditions"], provenance=provenance)
        # Finish indexing even if a prior worker stopped after persisting the outcome.
        attach_reported_outcome(project, outcome)
        bind_knowledge(project, run["project_id"], "experiment_plan_outcome", outcome["id"])
        index_project(project, run["project_id"])
        export_wiki(project, project.root / "vault")
        receipt = {"status": "synced", "trial_id": trial, "outcome_id": outcome["id"],
                   "plan_id": plan_id, "project_id": run["project_id"], "new_api_calls": 0}
        _write(outbox / (trial + ".receipt.json"), receipt)
        return receipt


if __name__ == "__main__":
    try:
        result = import_outcome(*sys.argv[1:])
    except Exception as exc:
        print(json.dumps({"status": "needs_sync", "reason": str(exc)}, ensure_ascii=False))
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False))
