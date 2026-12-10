"""Recover the diagnostic from an interrupted experiment run."""

import shutil
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from .paths import trial_dir
from .trial_artifacts import read_trial_json


def saved_repair_blockers(competition: str, trial_id: str) -> list[str]:
    directory = trial_dir(competition, trial_id)
    latest = read_trial_json(directory, "auto_loop_trial.json")
    if not str(latest.get("status") or "").startswith("code_writer_"):
        return []
    contract = read_trial_json(directory, "contract_coding_result.json")
    coding = read_trial_json(directory, "workspace_coding_result.json")
    return list(dict.fromkeys(str(issue) for issue in [
        *(latest.get('issues') or []), *(contract.get('issues') or []),
        *(coding.get('blocking_issues') or [])] if issue))


def saved_execution_failure(competition: str, trial_id: str) -> dict[str, Any]:
    directory = trial_dir(competition, trial_id)
    loop_result = read_trial_json(directory, "auto_loop_trial.json")
    if loop_result.get("status") == "completed":
        return {}
    if loop_result.get('status') == 'execution_evidence_blocked':
        evidence = read_trial_json(directory, 'code_writer_evidence.json')
        return {'status':'execution_evidence_blocked', 'blocked_stage':'execution_evidence',
                'issues':evidence.get('issues') or loop_result.get('issues') or [],
                'error_kind':evidence.get('error_kind'),
                'next_action':evidence.get('next_action') or 'revise-demo-plan'}
    from .execution_environment import PREPARATION_REQUIRED, is_environment_failure
    if loop_result.get('status')==PREPARATION_REQUIRED:return {}
    after_coding = read_trial_json(directory, "workspace_after_coding_cycle.json")
    if after_coding.get("status") in {"workspace_run_failed", "workspace_run_incomplete_artifacts",
                                      "workspace_run_invalid_artifacts", "metrics_blocked", "metrics_invalid"}:
        if is_environment_failure(after_coding):return {}
        return after_coding
    run = read_trial_json(directory, "workspace_run.json")
    if run.get("status") in {"failed", "incomplete_artifacts", "invalid_artifacts"}:
        if is_environment_failure(run):return {}
        return {"status": f"workspace_run_{run['status']}", "workspace_run": run}
    if str(loop_result.get("status") or "").startswith("code_writer_"):
        return {**loop_result, "issues": saved_repair_blockers(competition, trial_id)}
    if loop_result.get('status') and loop_result.get('status') not in {'planned', 'running'}:
        return loop_result
    return {}


def archive_retry_outputs(competition: str, trial_id: str, profile: dict[str, Any]) -> None:
    root = Path(profile["project_root"]).resolve()
    paths = {Path(relative) for entries in profile.get("artifacts", {}).values() for relative in entries}
    if any(path.parent == Path("outputs") for path in paths):
        paths.add(Path("outputs/model.joblib"))
    archive = None
    for relative in sorted(paths):
        source = root / relative
        if relative.is_absolute() or not source.resolve().is_relative_to(root) or not source.is_file():
            continue
        if archive is None:
            directory = trial_dir(competition, trial_id) / "internal" / "retry_outputs"
            directory.mkdir(parents=True, exist_ok=True)
            archive = Path(mkdtemp(prefix="attempt-", dir=directory))
        target = archive / source.resolve().relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))


def runtime_failure_context(after_coding: dict[str, Any]) -> dict[str, Any]:
    from .failure_recovery import failure_context
    run = after_coding.get("workspace_run") or {}
    failure = run.get("failure") or {}
    command = next((item for item in reversed(run.get("command_results") or [])
                    if item.get("returncode") not in (None, 0)), {})
    log_tail = ""
    if path := command.get("log_path"):
        try:
            lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = "\n".join(lines[-45:]).strip()[-5000:]
        except OSError:
            pass
    return {
        "after_coding_status": after_coding.get("status"),
        "failed_stage": run.get("failed_stage") or command.get("stage") or after_coding.get('blocked_stage'),
        "failed_command": command.get("command"),
        "returncode": command.get("returncode"),
        "failure_type": failure.get("failure_type"),
        "matched_pattern": failure.get("matched_pattern"),
        "issues": after_coding.get("issues") or run.get("artifact_issues") or run.get("issues") or [],
        "error": failure.get("error") or after_coding.get('error'),
        "log_tail": log_tail,
        "diagnostics": failure_context(after_coding, 'execution'),
        **({"change_verification": run["change_verification"]} if run.get("change_verification") else {}),
    }
