from __future__ import annotations

import argparse
import atexit
import json
import os
import socket
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_agent.agents.memory import log_decision  # noqa: E402
from research_agent.agents.submission import submit_trial  # noqa: E402
from research_agent.cli_app import (  # noqa: E402
    check_dacon_submission_limit,
    dacon_auto_submit_allowed,
)
from research_agent.contract_coding import (  # noqa: E402
    build_contract_handoff,
    load_sample_preview,
    run_contract_code_writer,
    validate_contract_code,
    write_contract_coding_request,
)
from research_agent.demo_one_cycle import prepare_adopted_paper_plan, prepare_workspace_trial_plan, revalidate_saved_workspace_plan  # noqa: E402
from research_agent.execution_facts import resolve_trial_plan  # noqa: E402
from research_agent.trial_base import select_code_base, validate_code_base  # noqa: E402
from research_agent.execution_profile import (  # noqa: E402
    CONTRACT_MODEL,
    ensure_submission_scope,
    execution_model,
    load_execution_profile,
    validate_execution_profile,
)
from research_agent.graph.workspace_loop_graph import (  # noqa: E402
    DUPLICATE_RETRY_LIMIT,
    WorkspaceLoopCallbacks,
    record_trial_attempt,
    resume_workspace_loop_graph,
    run_workspace_loop_graph,
    workspace_loop_checkpointer,
    workspace_loop_thread_has_pending_work,
)
from research_agent.policies import DEFAULT_HIGH_COST_MODEL  # noqa: E402
from research_agent.paths import trial_dir  # noqa: E402
from research_agent.runtime_repair import archive_retry_outputs, runtime_failure_context as _runtime_failure_context, saved_execution_failure  # noqa: E402
from research_agent.submission_policy import automatic_submission_allowed  # noqa: E402
from research_agent.trial_detail_record import track_trial_run  # noqa: E402
from research_agent.integrations.kaggle_cli import check_cli_auth  # noqa: E402
from research_agent.state_db import list_pending_actions  # noqa: E402
from research_agent.state_db_sync import sync_state_db  # noqa: E402
from research_agent.store import load_state, write_text  # noqa: E402
from research_agent.trial_artifacts import (  # noqa: E402
    organize_trial_artifacts,
    prepare_trial_execution_facts,
    reconcile_trial_execution_metadata,
    trial_artifact_path,
)
from research_agent.trial_decision import load_latest_decision_context  # noqa: E402
from research_agent.workspace_after_coding import run_workspace_after_coding  # noqa: E402
from research_agent.workspace_code_writer import restore_pre_edit_files, run_workspace_code_writer  # noqa: E402
from research_agent.runtime_contract import (  # noqa: E402
    evaluate_predict_sensitivity,
    run_predict_sensitivity_probe,
)
from research_agent.workspace_coding_handoff import (  # noqa: E402
    DATA_LOADER_INIT_TRIAL_ID,
    HARNESS_INIT_TRIAL_ID,
    _competition_data_dir,
    generate_data_loader,
    generate_scoring_harness,
    prepare_workspace_coding_handoff,
)
from research_agent.workspace_metrics_collector import collect_workspace_metrics  # noqa: E402
from research_agent.workspace_next_gate import plan_next_workspace_trial  # noqa: E402
from research_agent.workspace_result_cycle import process_workspace_result  # noqa: E402
from research_agent.workspace_runner import run_workspace_pipeline  # noqa: E402
from research_agent.user_insight_policy import (  # noqa: E402
    build_next_trial_user_insight_override,
    latest_user_insight_record,
    insight_target_trial,
    mark_user_insight_applied,
)


# A hard wall-clock cap on the whole process, not just individual API calls.
# Fargate bills for every hour a task's container keeps running with no
# built-in timeout of its own -- a stuck retry loop anywhere below (LLM
# calls, workspace execution, planning) would otherwise run up cost
# unbounded until someone notices and stops it by hand. This is deliberately
# a blunt, top-level watchdog rather than threading a deadline through every
# nested retry loop in run_code_writer_trial/run_contract_code_writer_trial:
# those are complex enough already, and a watchdog here bounds the worst
# case regardless of which one gets stuck.
DEFAULT_MAX_RUNTIME_SECONDS = int(
    os.environ.get("RESEARCH_AGENT_MAX_RUNTIME_SECONDS", str(2 * 60 * 60))
)

DEFAULT_RUNTIME_DIR = ROOT / "demo_workspaces" / "_runtime"
RUNTIME_DIR = Path(os.environ.get("RESEARCH_AGENT_RUNTIME_DIR", str(DEFAULT_RUNTIME_DIR))).expanduser().resolve()
STATE_PATH = RUNTIME_DIR / "auto_loop_state.json"
LOCK_PATH = RUNTIME_DIR / "auto_loop.lock"
PAUSE_REQUEST_PATH = RUNTIME_DIR / "pause.request"
LOCK_LEASE_SECONDS = 180
LOCK_HEARTBEAT_SECONDS = 30
_LOCK_OWNER_TOKEN = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"
_lock_heartbeat_stop: threading.Event | None = None


def now_text() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def save_loop_state(**updates: Any) -> dict[str, Any]:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    state = load_json(STATE_PATH)
    previous = dict(state)
    state.update(updates)
    state["updated_at"] = now_text()
    # UI polling can briefly hold a Windows read handle without delete sharing.
    # Use the same unique-temp, bounded-retry writer as execution observations.
    from execution_core.observation import atomic_json
    atomic_json(STATE_PATH, state)
    from research_agent.workflow_progress import record_transition
    record_transition(previous, state)
    return state


def acquire_loop_lock() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            descriptor = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            existing_lock = load_json(LOCK_PATH)
            if _lock_is_active(existing_lock):
                owner = existing_lock.get("pid")
                raise SystemExit(f"Another auto loop is already running (PID {owner}).")
            try:
                LOCK_PATH.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(json.dumps(_new_lock_lease()) + "\n")
        _start_lock_heartbeat()
        atexit.register(release_loop_lock)
        return
    raise SystemExit("Could not acquire the auto-loop lock.")


def load_lock_owner() -> int | None:
    try:
        value = json.loads(LOCK_PATH.read_text(encoding="utf-8")).get("pid")
        return int(value) if value is not None else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _new_lock_lease() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "owner_token": _LOCK_OWNER_TOKEN,
        "started_at": now_text(),
        "expires_at_epoch": time.time() + LOCK_LEASE_SECONDS,
    }


def _lock_is_active(lock: dict[str, Any]) -> bool:
    """Treat a remote Fargate PID as a lease, never as this container's PID.

    Every Fargate task starts its workload as PID 1. The old PID-only check
    therefore made a dead task's EFS lock look alive to every later task.
    """
    expires_at = lock.get("expires_at_epoch")
    try:
        if float(expires_at) > time.time():
            return True
    except (TypeError, ValueError):
        pass
    owner = lock.get("pid")
    return bool(lock.get("owner_token") == _LOCK_OWNER_TOKEN and isinstance(owner, int) and process_is_alive(owner))


def _renew_lock_lease() -> None:
    current = load_json(LOCK_PATH)
    if current.get("owner_token") != _LOCK_OWNER_TOKEN:
        return
    temporary = LOCK_PATH.with_suffix(LOCK_PATH.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(_new_lock_lease()) + "\n", encoding="utf-8")
    temporary.replace(LOCK_PATH)


def _start_lock_heartbeat() -> None:
    global _lock_heartbeat_stop
    if _lock_heartbeat_stop is not None:
        _lock_heartbeat_stop.set()
    stop = threading.Event()
    _lock_heartbeat_stop = stop

    def _heartbeat() -> None:
        while not stop.wait(LOCK_HEARTBEAT_SECONDS):
            _renew_lock_lease()

    thread = threading.Thread(target=_heartbeat, name="auto-loop-lock-heartbeat", daemon=True)
    thread.start()


def process_is_alive(pid: int) -> bool:
    from research_agent.process_status import process_is_running

    return process_is_running(pid)


def release_loop_lock() -> None:
    global _lock_heartbeat_stop
    if _lock_heartbeat_stop is not None:
        _lock_heartbeat_stop.set()
        _lock_heartbeat_stop = None
    if load_json(LOCK_PATH).get("owner_token") != _LOCK_OWNER_TOKEN:
        return
    try:
        LOCK_PATH.unlink()
    except FileNotFoundError:
        pass


def pause_is_requested() -> bool:
    return PAUSE_REQUEST_PATH.exists() or bool(load_json(STATE_PATH).get("pause_requested"))


def clear_pause_request() -> None:
    try:
        PAUSE_REQUEST_PATH.unlink()
    except FileNotFoundError:
        pass


def next_trial_id(trial_id: str) -> str:
    prefix, _, number = trial_id.rpartition("_")
    try:
        return f"{prefix}_{int(number) + 1:03d}"
    except ValueError:
        return "trial_002"


def previous_trial_id(trial_id: str) -> str | None:
    prefix, _, number = trial_id.rpartition("_")
    try:
        value = int(number)
    except ValueError:
        return None
    if value <= 1:
        return None
    return f"{prefix}_{value - 1:03d}"


def trial_sequence(start_trial: str, max_trials: int) -> list[str]:
    trials = [start_trial]
    while len(trials) < max_trials:
        trials.append(next_trial_id(trials[-1]))
    return trials


def objective_for(competition: str, profile: dict[str, Any]) -> str:
    state = load_state(competition)
    value = (
        profile.get("objective")
        or (state.get("competition") or {}).get("objective")
        or (state.get("current_state") or {}).get("objective")
        or "maximize"
    )
    return str(value) if str(value) in {"maximize", "minimize"} else "maximize"


def submission_artifact_path(profile: dict[str, Any]) -> str | None:
    paths = profile.get("artifacts", {}).get("submission") or []
    if not paths:
        return None
    path = Path(profile["project_root"]) / str(paths[0])
    return str(path.resolve())


def local_score_for(trial_id: str, metrics_collection: dict[str, Any]) -> float | None:
    value = metrics_collection.get("cv_score")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    metrics = load_json(trial_dir(str(metrics_collection.get("competition")), trial_id) / "metrics.json")
    value = metrics.get("cv_score")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


@track_trial_run(lambda competition, trial_id: trial_dir(competition, trial_id))
def run_one_trial(
    competition: str,
    trial_id: str,
    *,
    submit: bool,
    kaggle_slug: str | None,
    poll_attempts: int,
    poll_interval_seconds: float,
    code_writer: bool = False,
    model: str = DEFAULT_HIGH_COST_MODEL,
    provider: str = "openai",
    allow_api: bool = False,
    trial_llm_calls: int | None = None,
    strategy_calls_today: int | None = None,
    dacon_competition_id: str | None = None,
    dacon_team_name: str | None = None,
) -> dict[str, Any]:
    save_loop_state(
        status="running",
        phase="validating_profile",
        competition=competition,
        current_trial=trial_id,
        next_trial=trial_id,
    )
    from research_agent.personal_experiment import load_registration
    if load_registration(competition):
        from research_agent.personal_runtime import prepare_personal_runtime
        try:
            personal_profile = load_execution_profile(competition)
            prepare_personal_runtime(competition, trial_id=trial_id, freeze=True, worker=True,
                                     python=personal_profile.get('python'))
            if code_writer:
                from research_agent.personal_experiment import settings_for_planner
                context = settings_for_planner(competition, trial_id)
                saved_plan = load_json(trial_artifact_path(trial_dir(competition, trial_id), 'demo_experiment_plan.json'))
                if saved_plan and saved_plan.get('personal_input_revision') != context['input_revision']:
                    save_loop_state(phase='planning')
                    updated = prepare_workspace_trial_plan(
                        competition, trial_id, source_trial_id=saved_plan.get('source_trial_id'),
                        model=model, provider=provider, allow_api=allow_api, force_replan=True)
                    if updated.get('plan', {}).get('status') != 'ready':
                        return {'competition': competition, 'trial_id': trial_id,
                                'status': 'blocked_personal_plan', 'planning': updated}
        except (ValueError, OSError) as error:
            return {'competition': competition, 'trial_id': trial_id, 'status': 'blocked_personal_context',
                    'issues': [str(error)]}
    validation = validate_execution_profile(competition)
    if validation["status"] != "ready":
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": "blocked_execution_profile",
            "validation": validation,
        }
    profile = load_execution_profile(competition)
    from research_agent.execution_environment import guard_execution_environment, requested_environment
    if not (code_writer and profile.get('execution_model')=='contract'):
        if requested_environment(competition,trial_id):save_loop_state(phase='checking_execution_environment')
        environment_block=guard_execution_environment(competition,trial_id,profile=profile)
        if environment_block:
            write_loop_trial_result(environment_block)
            return environment_block
    if submit and not automatic_submission_allowed(competition, profile):
        print('Automatic submission disabled by competition policy; running local evaluation only.', flush=True)
        submit = False
    if submit and not dacon_competition_id:
        save_loop_state(phase="checking_submission_auth")
        auth = check_cli_auth(ROOT)
        if not auth["ok"]:
            result = {
                "competition": competition,
                "trial_id": trial_id,
                "status": "submission_kaggle_auth_failed",
                "submission_run": {"status": "kaggle_auth_failed", "auth_check": auth},
                "reason": "Kaggle authentication failed before training; update the operator credentials and retry.",
            }
            write_loop_trial_result(result)
            return result
    code_stage_result: dict[str, Any] | None = None
    recovered_execution = _recover_completed_execution(competition, trial_id) if code_writer else None
    if recovered_execution:
        save_loop_state(phase="resuming_after_execution")
        workspace_run = recovered_execution["workspace_run"]
        metrics_collection = recovered_execution["metrics_collection"]
        result_cycle = {}
        code_stage_result = {
            "status": "completed",
            "code_writer": {
                "status": "resumed",
                "resume_stage": "after_execution",
            },
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
        }
    elif code_writer and has_coding_plan(competition, trial_id):
        save_loop_state(phase="coding")
        run_result = run_code_writer_trial(
            competition,
            trial_id,
            model=model,
            provider=provider,
            allow_api=allow_api,
            trial_llm_calls=trial_llm_calls,
            strategy_calls_today=strategy_calls_today,
        )
        if run_result.get("status") != "completed":
            write_loop_trial_result(run_result)
            return run_result
        code_stage_result = run_result
        workspace_run = run_result.get("workspace_run") or {}
        metrics_collection = run_result.get("metrics_collection") or {}
        result_cycle = {}
    else:
        save_loop_state(phase="executing")
        workspace_run = run_workspace_pipeline(competition, trial_id, run_now=True)
        if workspace_run.get("status") != "completed":
            if workspace_run.get('status')=='execution_environment_preparation_required':return workspace_run
            return {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"workspace_run_{workspace_run.get('status')}",
                "workspace_run": workspace_run,
            }
        metrics_collection = collect_workspace_metrics(competition, trial_id)
        if metrics_collection.get("status") != "collected":
            return {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"metrics_{metrics_collection.get('status')}",
                "workspace_run": workspace_run,
                "metrics_collection": metrics_collection,
            }
        result_cycle = {}

    if not workspace_run or workspace_run.get("status") != "completed":
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": f"workspace_run_{workspace_run.get('status')}",
            "workspace_run": workspace_run,
        }
    if not metrics_collection or metrics_collection.get("status") != "collected":
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": f"metrics_{metrics_collection.get('status')}",
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
        }
    # Final, unbypassable gate. run_code_writer_trial has its own copy of this
    # check, but that one exists to *coach* -- it retries with feedback so the
    # writer can fix itself. It only runs on the coding path, so a resumed or
    # plain execution used to sail past it: trial_002 shipped a constant
    # {x:0,y:0,z:0} predictor twice because resume skipped the whole function.
    # Every branch above converges here, before the score is reconciled,
    # synced or submitted, so a meaningless score stops here.
    constant_issues = _constant_predictor_issues(competition, trial_id)
    if constant_issues:
        log_decision(
            competition,
            trial_id,
            decision_type="constant_predictor_blocked",
            decision="blocked",
            reason="predict() returned an identical result for every sample; its score cannot reflect the change under test.",
            evidence={"issues": constant_issues},
            next_action="force_replan_next_cycle",
        )
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": "blocked_constant_predictor",
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
            "constant_predictor_issues": constant_issues,
        }
    save_loop_state(phase="validating_execution_facts")
    consistency = reconcile_trial_execution_metadata(competition, trial_id)
    if consistency.get("status") == "blocked":
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": "blocked_execution_metadata",
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
            "execution_consistency": consistency,
        }
    # Execution evidence is available even when external submission fails.
    mark_user_insight_applied(competition, trial_id, prepare_trial_execution_facts(competition, trial_id))
    submission_run = None
    prior_submission = load_json(trial_artifact_path(trial_dir(competition, trial_id), "submission_run.json")) if recovered_execution else {}
    requires_score = bool(kaggle_slug) and not dacon_competition_id
    # Resolve the daily limit here (not just from cache) so a competition
    # whose dashboard was never opened still gets checked before the loop
    # ever attempts a submission -- otherwise an unresolved "unknown" limit
    # was silently treated the same as "no limit" and auto-submitted anyway,
    # defeating the safe-by-default off setting.
    dacon_limit_known = (
        bool(submit and dacon_competition_id)
        and check_dacon_submission_limit(competition).get("daily_submission_limit") is not None
    )
    if submit and prior_submission and _submission_blocking_issue(prior_submission, requires_score=requires_score) is None:
        submission_run = prior_submission
    elif submit and dacon_competition_id and dacon_limit_known and not dacon_auto_submit_allowed(competition):
        # A known daily submission limit exists and the researcher has not
        # opted in to auto-submit -- skip the actual DACON API call entirely
        # rather than risk burning the scarce daily quota automatically.
        # Local results and next-trial planning proceed as normal; the
        # trial can be submitted on demand later from the dashboard.
        submission_run = {
            "status": "skipped_daily_limit_known",
            "reason": (
                "Daily DACON submission limit is known and auto-submit is not enabled -- "
                "skipped automatic submission. Submit this trial manually when ready."
            ),
        }
    elif submit:
        save_loop_state(phase="submitting")
        submission_file = submission_artifact_path(profile)
        if not submission_file:
            status = "blocked_missing_submission_artifact"
            submission_run = {"status": status, "reason": "execution_profile artifacts.submission is missing"}
        else:
            submission_scope = ensure_submission_scope(competition)
            message = f"{submission_scope} {trial_id} local CV {local_score_for(trial_id, metrics_collection) or 0:.6f}"
            # Route to whichever platform adapter this competition declared.
            # DACON's submission API returns no leaderboard score or rank, so
            # only the Kaggle path can require post-submission score evidence.
            if dacon_competition_id:
                platform_kwargs: dict[str, Any] = {
                    "dacon_competition_id": dacon_competition_id,
                    "dacon_team_name": dacon_team_name,
                    "dacon_message": message,
                }
            else:
                platform_kwargs = {
                    "kaggle_competition_slug": kaggle_slug or competition,
                    "kaggle_message": message,
                }
            submission_run = submit_trial(
                competition=competition,
                trial_id=trial_id,
                version_name=f"{submission_scope}_{trial_id}_auto",
                submission_file=submission_file,
                objective=objective_for(competition, profile),
                poll_leaderboard=False,
                poll_attempts=poll_attempts,
                poll_interval_seconds=poll_interval_seconds,
                notes="Submitted by generic_workspace_auto_loop.py",
                **platform_kwargs,
            )
        submission_block = _submission_blocking_issue(
            submission_run,
            requires_score=bool(kaggle_slug) and not dacon_competition_id,
        )
        if submission_block:
            result = {
                "competition": competition,
                "trial_id": trial_id,
                "status": submission_block,
                "workspace_run": workspace_run,
                "metrics_collection": metrics_collection,
                "workspace_result_cycle": result_cycle,
                "submission_run": submission_run,
            }
            if code_stage_result:
                result["handoff"] = code_stage_result.get("handoff")
                result["code_writer"] = code_stage_result.get("code_writer")
                result["after_coding"] = code_stage_result.get("after_coding")
            write_loop_trial_result(result)
            return result
    save_loop_state(phase="analyzing_result")
    result_cycle = process_workspace_result(competition, trial_id)
    if result_cycle.get("status") == "blocked":
        result = {
            "competition": competition,
            "trial_id": trial_id,
            "status": "result_cycle_blocked",
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
            "execution_consistency": consistency,
            "workspace_result_cycle": result_cycle,
            "submission_run": submission_run,
        }
        write_loop_trial_result(result)
        return result
    save_loop_state(phase="organizing_artifacts")
    artifact_summary = organize_trial_artifacts(
        competition, trial_id, low_cost_user_summary=False, allow_api=allow_api
    )
    result = {
        "competition": competition,
        "trial_id": trial_id,
        "status": "completed",
        "workspace_run": workspace_run,
        "metrics_collection": metrics_collection,
        "workspace_result_cycle": result_cycle,
        "execution_consistency": consistency,
        "submission_run": submission_run,
        "artifact_summary": artifact_summary,
    }
    if code_stage_result:
        result["handoff"] = code_stage_result.get("handoff")
        result["code_writer"] = code_stage_result.get("code_writer")
        result["after_coding"] = code_stage_result.get("after_coding")
    write_loop_trial_result(result)
    return result


def _recover_completed_execution(competition: str, trial_id: str) -> dict[str, Any] | None:
    out_dir = trial_dir(competition, trial_id)
    validation = load_json(trial_artifact_path(out_dir, "workspace_coding_result_validation.json"))
    if not validation:
        # Contract execution records acceptance in its own artifact, not the
        # legacy workspace code-writer validation file.
        validation = load_json(trial_artifact_path(out_dir, "contract_coding_result.json"))
    workspace_run = load_json(trial_artifact_path(out_dir, "workspace_run.json"))
    metrics_collection = load_json(trial_artifact_path(out_dir, "metrics_collection.json"))
    if (
        validation.get("status") == "accepted"
        and workspace_run.get("status") == "completed"
    ):
        if metrics_collection.get('status') != 'collected':
            metrics_collection = collect_workspace_metrics(competition, trial_id)
        return {
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
        }
    return None


def _submission_blocking_issue(submission_run: dict[str, Any] | None, *, requires_score: bool) -> str | None:
    if not submission_run:
        return "submission_missing_result"
    status = str(submission_run.get("status") or "")
    # The submission agent compares the generated file with prior submissions
    # before contacting Kaggle.  An exact match means the external submission
    # was intentionally skipped, not that the trial or the worker failed.
    # Keep processing the local result so the next trial can be planned.
    if status == "duplicate_submission":
        return None
    if status not in {"submitted", "recorded"}:
        return f"submission_{status or 'unknown'}"
    if requires_score and submission_run.get("submitted_lb_score") is None:
        return "submission_missing_leaderboard_score"
    return None


def has_coding_plan(competition: str, trial_id: str) -> bool:
    out_dir = trial_dir(competition, trial_id)
    plan_exists = (out_dir / "next_experiment.md").exists() or (out_dir / "demo_experiment_plan.json").exists()
    return plan_exists and (out_dir / "continuation_context.json").exists()


PLANNED_STATUSES = {
    "planned",
    "planned_with_deferred_review",
    "planned_with_pending_review",
}


def prepare_trial_for_code(args: argparse.Namespace, trial_id: str) -> dict[str, Any]:
    if has_coding_plan(args.competition, trial_id):
        if _paper_review_pending(args.competition, trial_id):
            return {"status": "awaiting_paper_review", "trial_id": trial_id}
        existing = load_json(trial_artifact_path(trial_dir(args.competition, trial_id), "demo_experiment_plan.json"))
        from research_agent.personal_experiment import settings_for_planner

        settings = settings_for_planner(args.competition, trial_id)
        if settings and (existing.get("personal_settings_revision") != settings["settings_revision"]
                         or existing.get('personal_input_revision') != settings.get('input_revision')):
            return prepare_workspace_trial_plan(
                args.competition, trial_id, source_trial_id=existing.get("source_trial_id") or previous_trial_id(trial_id),
                model=args.model, provider=args.provider, allow_api=args.allow_api,
                trial_llm_calls=args.trial_llm_calls, strategy_calls_today=args.strategy_calls_today, force_replan=True,
            )
        if any(str(issue).startswith("change_verification_") for issue in existing.get("issues", [])):
            restored_plan = revalidate_saved_workspace_plan(args.competition, trial_id, existing)
            if restored_plan:
                return restored_plan
            source_trial = existing.get("source_trial_id") or previous_trial_id(trial_id)
            if source_trial:
                return plan_following_trial(args, source_trial, trial_id)
        if existing.get("paper_proposal_id"):
            adoption = prepare_adopted_paper_plan(args.competition, trial_id, existing)
            if adoption is not None:
                return adoption
        if not existing and (source_trial := previous_trial_id(trial_id)):
            source_submission = load_json(trial_artifact_path(
                trial_dir(args.competition, source_trial), "submission_run.json",
            ))
            if (source_submission.get("status") == "duplicate_submission"
                    and source_submission.get("duplicate_of_trial_id") != source_trial):
                return plan_following_trial(args, source_trial, trial_id)
        revised = revise_planned_trial_for_pending_insight(args, trial_id)
        if revised is not None:
            return revised
        # Files establish that a draft exists, not that it is runnable. The
        # common preparation path validates and repairs saved plans too.
        return prepare_workspace_trial_plan(
            args.competition, trial_id,
            source_trial_id=existing.get('source_trial_id') or previous_trial_id(trial_id),
            model=args.model, provider=args.provider, allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls, strategy_calls_today=args.strategy_calls_today,
        )

    source_trial = previous_trial_id(trial_id)
    if source_trial is None:
        save_loop_state(phase="planning", current_trial=trial_id, next_trial=trial_id)
        return prepare_workspace_trial_plan(
            args.competition,
            trial_id,
            source_trial_id=None,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
        )
    return plan_following_trial(args, source_trial, trial_id)


def _paper_review_pending(competition: str, trial_id: str) -> bool:
    if os.environ.get("RESEARCH_AGENT_DESKTOP_PAPER") != "1":
        return False
    from research_agent.paper_proposal import pending_proposal

    plan = load_json(trial_artifact_path(trial_dir(competition, trial_id), "demo_experiment_plan.json"))
    return pending_proposal(competition, plan.get("paper_proposal_id"))


def plan_following_trial(
    args: argparse.Namespace,
    source_trial: str,
    target_trial: str,
) -> dict[str, Any]:
    existing = load_json(trial_artifact_path(trial_dir(args.competition, target_trial), "demo_experiment_plan.json"))
    if existing.get("paper_proposal_id"):
        adoption = prepare_adopted_paper_plan(args.competition, target_trial, existing)
        if adoption is not None:
            return adoption
    save_loop_state(
        phase="planning_next",
        current_trial=None,
        next_trial=target_trial,
    )
    result = plan_next_workspace_trial(
        args.competition,
        source_trial,
        target_trial,
        allow_api=args.allow_api,
    )
    if result.get("status") not in PLANNED_STATUSES:
        return result
    next_experiment = result.get("next_experiment") if isinstance(result.get("next_experiment"), dict) else {}
    override = (
        next_experiment.get("user_insight_override")
        if isinstance(next_experiment.get("user_insight_override"), dict)
        else None
    )
    # Always ask the LLM-driven planner for a concrete, evidence-specific plan --
    # not only when a user insight happens to be active. It already uses
    # decision_context (active_axis, axis_attempt_count, rejected_axes) as primary
    # evidence on its own, so it can name a specific next candidate even with no
    # insight text at all, instead of falling back to generic axis-template
    # wording. A rule-based draft remains available for review if preparation
    # fails, but cannot substitute for a validated runnable plan.
    save_loop_state(phase="revising_plan", current_trial=None, next_trial=target_trial)
    detailed = prepare_workspace_trial_plan(
        args.competition,
        target_trial,
        source_trial_id=source_trial,
        model=args.model,
        provider=args.provider,
        allow_api=args.allow_api,
        trial_llm_calls=args.trial_llm_calls,
        strategy_calls_today=args.strategy_calls_today,
        user_insight_override=override,
        force_replan=True,
    )
    return detailed


def revise_planned_trial_for_pending_insight(
    args: argparse.Namespace,
    trial_id: str,
) -> dict[str, Any] | None:
    source_trial = previous_trial_id(trial_id)
    if source_trial is None:
        return None
    existing_plan = load_json(trial_dir(args.competition, trial_id) / "demo_experiment_plan.json")
    applied_override = (
        existing_plan.get("user_insight_override")
        if isinstance(existing_plan.get("user_insight_override"), dict)
        else {}
    )
    override = build_next_trial_user_insight_override(
        args.competition,
        source_trial,
        trial_id,
        allow_api=args.allow_api,
    )
    if not override or override.get("status") != "active":
        if override and override.get('status')=='blocked':return {'status':'blocked_planning','issues':[override['reason']]}
        return None
    if applied_override.get('insight_id')==override.get('insight_id') and applied_override.get('active_axis')==override.get('active_axis') and applied_override.get('request_parser_version')==override.get('request_parser_version'):
        return None
    save_loop_state(phase="revising_plan", current_trial=None, next_trial=trial_id)
    return prepare_workspace_trial_plan(
        args.competition,
        trial_id,
        source_trial_id=source_trial,
        model=args.model,
        provider=args.provider,
        allow_api=args.allow_api,
        trial_llm_calls=args.trial_llm_calls,
        strategy_calls_today=args.strategy_calls_today,
        user_insight_override=override,
        force_replan=True,
    )


def _previous_cycle_ignored_feedback_source_trial(competition: str, trial_id: str) -> str | None:
    """If the last persisted attempt for this trial was itself a corrective
    retry (coding_feedback was non-empty) and it still hit the exact same
    guardrail issue it was warned about, a fresh cycle retrying the same way
    again is pointless -- return the source trial to re-plan from instead.

    Returns None when there is nothing to act on (no previous attempt, the
    previous attempt succeeded, or it failed on a different/new issue).
    """
    out_dir = trial_dir(competition, trial_id)
    handoff_path = out_dir / "workspace_coding_handoff.json"
    result_path = out_dir / "workspace_coding_result.json"
    if not handoff_path.exists() or not result_path.exists():
        return None
    try:
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if result.get("status") == "completed":
        return None
    feedback = handoff.get("coding_feedback")
    if not isinstance(feedback, dict) or not feedback:
        return None
    rejected = {str(item) for item in feedback.get("rejected_issues", []) or []}
    if not rejected:
        return None
    issues = {str(item) for item in result.get("blocking_issues", []) or []}
    if not (issues & rejected):
        return None
    return str(handoff.get("source_trial_id") or "") or None


def run_code_writer_trial(
    competition: str,
    trial_id: str,
    *,
    model: str,
    provider: str,
    allow_api: bool,
    trial_llm_calls: int | None,
    strategy_calls_today: int | None,
) -> dict[str, Any]:
    # Single dispatch point, mirroring run_workspace_pipeline: the competition's
    # own profile decides, not the caller. The legacy retry machinery below is
    # built entirely around patch-mismatch and snapshot-context failures that
    # cannot happen under the contract model, so a contract competition takes
    # a separate, much shorter path rather than a branch threaded through it.
    try:
        profile = load_execution_profile(competition)
    except (FileNotFoundError, ValueError):
        profile = {}
    if execution_model(profile) == CONTRACT_MODEL:
        return run_contract_code_writer_trial(
            competition,
            trial_id,
            model=model,
            provider=provider,
            allow_api=allow_api,
            trial_llm_calls=trial_llm_calls,
            strategy_calls_today=strategy_calls_today,
        )

    saved_failure = saved_execution_failure(competition, trial_id)
    if saved_failure.get('blocked_stage') == 'execution_evidence':saved_failure = {}
    runtime_failure_context = _runtime_failure_context(saved_failure) if saved_failure else None
    ignored_feedback_source = None if saved_failure else _previous_cycle_ignored_feedback_source_trial(competition, trial_id)
    if ignored_feedback_source is not None:
        print(
            "Previous cycle's corrective retry repeated the exact same violation it was warned about; "
            "forcing a re-plan instead of retrying the same way again...",
            flush=True,
        )
        _force_replan_same_trial(
            competition,
            trial_id,
            source_trial_id=ignored_feedback_source,
            model=model,
            provider=provider,
            allow_api=allow_api,
            trial_llm_calls=trial_llm_calls,
            strategy_calls_today=strategy_calls_today,
        )
    last_blocked: dict[str, Any] | None = None
    coding_feedback: dict[str, Any] | None = None
    replanned = False
    for attempt in range(1, 5):
        expanded_retry = attempt > 1 or bool(runtime_failure_context)
        if expanded_retry and profile.get("project_root"):
            restore_pre_edit_files(competition, trial_id, profile)
        if runtime_failure_context:
            runtime_failure_context["restart_from_base"] = True
            if profile.get("project_root"):
                archive_retry_outputs(competition, trial_id, profile)
            print(f"Restarting {trial_id} from the base after failure in {runtime_failure_context.get('failed_stage') or 'execution'}...", flush=True)
        elif coding_feedback:
            print("Code writer's previous attempt was blocked by automated review; retrying with that feedback...", flush=True)
        elif expanded_retry:
            print("Code writer blocked by missing code snapshot context; regenerating expanded handoff and retrying...", flush=True)
        handoff = prepare_workspace_coding_handoff(
            competition,
            trial_id,
            expanded_snapshot=expanded_retry,
            retry_reason=(
                "workspace_runtime_failure"
                if runtime_failure_context
                else "code_writer_blocked_review_feedback"
                if coding_feedback
                else ("code_writer_blocked_snapshot_context" if expanded_retry else None)
            ),
            runtime_failure_context=runtime_failure_context,
            coding_feedback=coding_feedback,
        )
        if handoff.get("status") != "ready":
            if not runtime_failure_context and attempt == 1 and _should_replan_for_plan_consistency(handoff.get("blocking_issues")):
                print(
                    "Code writer blocked because the plan does not match the base trial's actual code; "
                    "forcing a re-plan before retrying...",
                    flush=True,
                )
                _force_replan_same_trial(
                    competition,
                    trial_id,
                    source_trial_id=handoff.get("source_trial_id"),
                    model=model,
                    provider=provider,
                    allow_api=allow_api,
                    trial_llm_calls=trial_llm_calls,
                    strategy_calls_today=strategy_calls_today,
                )
                replanned = True
                continue
            return {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"handoff_{handoff.get('status')}",
                "handoff": handoff,
                "code_writer_attempt": attempt,
            }
        code_writer_result = run_workspace_code_writer(
            competition,
            trial_id,
            model=model,
            provider=provider,
            allow_api=allow_api,
            trial_llm_calls=trial_llm_calls,
            strategy_calls_today=strategy_calls_today,
        )
        if code_writer_result.get("status") != "accepted":
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"code_writer_{code_writer_result.get('status')}",
                "handoff": handoff,
                "code_writer": code_writer_result,
                "code_writer_attempt": attempt,
            }
            if runtime_failure_context:
                return last_blocked
            if attempt == 1 and _should_replan_after_code_writer_mismatch(last_blocked):
                print(
                    "Code writer blocked by a patch that does not match the base trial's actual code; "
                    "forcing a re-plan before retrying...",
                    flush=True,
                )
                _force_replan_same_trial(
                    competition,
                    trial_id,
                    source_trial_id=handoff.get("source_trial_id"),
                    model=model,
                    provider=provider,
                    allow_api=allow_api,
                    trial_llm_calls=trial_llm_calls,
                    strategy_calls_today=strategy_calls_today,
                )
                replanned = True
                continue
            feedback = _coding_feedback_from_blocked_result(last_blocked)
            if _should_retry_code_writer_block(last_blocked) and (attempt == 1 or (attempt == 2 and replanned and feedback)):
                coding_feedback = feedback
                continue
            if coding_feedback:
                rejected = {str(item) for item in coding_feedback.get("rejected_issues", []) or []}
                new_issues = {
                    str(item)
                    for item in [
                        *list(code_writer_result.get("blocking_issues") or []),
                        *list(code_writer_result.get("issues") or []),
                    ]
                }
                repeated = sorted(rejected & new_issues)
                if repeated:
                    last_blocked["feedback_ignored"] = True
                    log_decision(
                        competition,
                        trial_id,
                        decision_type="code_writer_feedback_ignored",
                        decision="blocked",
                        reason="Corrective retry repeated the exact same guardrail violation it was warned about.",
                        evidence={"rejected_issues": repeated},
                        next_action="force_replan_next_cycle",
                    )
            for issue in _guardrail_block_issues(last_blocked):
                print(f"Code validation blocked {trial_id}: {issue}", flush=True)
            return last_blocked
        if allow_api and trial_id not in {HARNESS_INIT_TRIAL_ID, DATA_LOADER_INIT_TRIAL_ID}:
            # The loader comes first: the harness calls into it, so a harness
            # generated against a broken loader can only be wrong.
            loader_status = generate_data_loader(
                competition, model=model, provider=provider, allow_api=allow_api
            )
            if loader_status.get("status") == "blocked":
                print(
                    "One-time data loader generation was blocked; continuing this trial without "
                    "the score stage for now (see loader_status for details).",
                    flush=True,
                )
        if allow_api and trial_id != HARNESS_INIT_TRIAL_ID:
            # Only attempted once the code writer's own result was accepted
            # -- that means predict_step.py just passed the scoring interface
            # check (load_samples()/predict() defined), so the harness has a
            # real, verified interface to call into. Attempting this before
            # any trial has ever written a compliant predict_step.py (e.g.
            # before trial_001) would always fail: the scaffold's default
            # predict_step.py doesn't define these functions either.
            harness_status = generate_scoring_harness(competition, model=model, provider=provider, allow_api=allow_api)
            if harness_status.get("status") == "blocked":
                print(
                    "One-time scoring harness generation was blocked; continuing this trial without "
                    "the score stage for now (see harness_status for details).",
                    flush=True,
                )
        constant_issues = _constant_predictor_issues(competition, trial_id)
        if constant_issues:
            if attempt == 1 and not runtime_failure_context:
                print(
                    "Predict returns the same output for every sample; asking the code writer to "
                    "actually use the input...",
                    flush=True,
                )
                coding_feedback = {"changed_files": ["predict_step.py"], "rejected_issues": constant_issues}
                continue
            # Detecting this and then running anyway would make the check
            # pointless: the trial's predictions cannot respond to anything,
            # so its score carries no information about the change it was
            # supposed to test.
            print(
                "Predict still returns the same output for every sample after a corrective retry; "
                "stopping instead of running a trial whose predictions cannot improve.",
                flush=True,
            )
            log_decision(
                competition,
                trial_id,
                decision_type="constant_predictor_blocked",
                decision="blocked",
                reason="predict() returned an identical result for every sample after a corrective retry.",
                evidence={"issues": constant_issues},
                next_action="force_replan_next_cycle",
            )
            return {
                "competition": competition,
                "trial_id": trial_id,
                "status": "code_writer_blocked",
                "handoff": handoff,
                "code_writer": code_writer_result,
                "constant_predictor_issues": constant_issues,
                "feedback_ignored": True,
                "code_writer_attempt": attempt,
            }
        after_coding = run_workspace_after_coding(
            competition,
            trial_id,
            run_now=True,
            finalize_result=False,
        )
        if after_coding.get("status") != "execution_completed":
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"after_coding_{after_coding.get('status')}",
                "handoff": handoff,
                "code_writer": code_writer_result,
                "after_coding": after_coding,
                "code_writer_attempt": attempt,
            }
            if not runtime_failure_context and allow_api and _should_retry_after_coding_failure(after_coding):
                runtime_failure_context = _runtime_failure_context(after_coding)
                continue
            return last_blocked
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": "completed",
            "handoff": handoff,
            "code_writer": code_writer_result,
            "after_coding": after_coding,
            "workspace_run": after_coding.get("workspace_run"),
            "metrics_collection": after_coding.get("metrics_collection"),
            "workspace_result_cycle": after_coding.get("workspace_result_cycle"),
            "code_writer_attempt": attempt,
        }
    return last_blocked or {"competition": competition, "trial_id": trial_id, "status": "code_writer_blocked"}


CONTRACT_CODE_WRITER_ATTEMPTS = 2


def run_contract_code_writer_trial(
    competition: str,
    trial_id: str,
    *,
    model: str,
    provider: str,
    allow_api: bool,
    trial_llm_calls: int | None,
    strategy_calls_today: int | None,
) -> dict[str, Any]:
    """The contract model's code-writing stage.

    Shorter than the legacy version above because execution_core's failures
    already come back structured -- a failed_stage and an error, or
    blocked_constant_predictor -- so one feedback path covers every failure
    instead of legacy's separate detectors for patch mismatches, missing
    snapshot context and repeated violations. There is nothing here for those
    to detect: the contract model always returns a whole file, never a patch.
    """
    from research_agent.execution_environment import guard_execution_environment, classify_execution_environment_failure, requested_environment
    if requested_environment(competition,trial_id):save_loop_state(phase='checking_execution_environment',current_trial=trial_id,next_trial=trial_id)
    environment_block=guard_execution_environment(competition,trial_id)
    if environment_block:return environment_block
    # The loader is a competition-level asset, not a modeling choice. A new
    # contract workspace starts empty, so establish and runtime-check it once
    # before asking for model.py; later trials keep it locked.
    save_loop_state(phase="initializing_data_loader", current_trial=trial_id, next_trial=trial_id)
    loader_status = generate_data_loader(
        competition, model=model, provider=provider, allow_api=allow_api
    )
    if loader_status.get("status") not in {"completed", "already_exists"}:
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": f"data_loader_{loader_status.get('status') or 'blocked'}",
            "data_loader": loader_status,
        }

    plan = resolve_trial_plan(competition, trial_id)
    plan_text = _read_text(trial_dir(competition, trial_id) / "next_experiment.md")
    primary_axis = str(plan.get("primary_change_axis") or "")
    plan_source_trial_id = plan.get("source_trial_id")
    loader_sample = load_sample_preview(competition)
    # A trial with no source at all is the first of its lineage -- a constant
    # submission-format baseline is a legitimate thing to run once, the same
    # exemption _constant_predictor_issues makes for the legacy path.
    is_baseline = not plan_source_trial_id

    # The trial to restore code from is not necessarily plan_source_trial_id.
    # plan_following_trial always passes the mechanically-previous trial as
    # source_trial_id for narrative continuity, but if that trial regressed,
    # recommended_base_trial (from the decision card) points at the last
    # trial that was actually good -- the diagram's "regress to previous
    # BEST" arrow. Legacy makes exactly this distinction as code_base_trial_id
    # in workspace_coding_handoff.py; missing it here would have restored the
    # rejected trial's code as everyone's starting point instead of the best
    # one's.
    fallback = load_latest_decision_context(competition) if "code_base_trial_id" not in plan else {}
    code_base_trial_id = select_code_base(plan, fallback)
    base_issues = validate_code_base(competition, trial_id, plan)
    if base_issues:
        return {"competition": competition, "trial_id": trial_id, "status": "planned_code_base_blocked", "issues": base_issues}

    saved_failure = saved_execution_failure(competition, trial_id)
    if saved_failure.get('blocked_stage') == 'execution_evidence':saved_failure = {}
    # A now-ready runtime starts a normal code-writing attempt. Historical
    # device failures must not be handed to the model repair agent.
    from research_agent.execution_environment import is_environment_failure
    if saved_failure and is_environment_failure(saved_failure):saved_failure={}
    feedback = _contract_repair_feedback(saved_failure) if saved_failure else None
    from research_agent.failure_recovery import investigate_failure, record_outcome, capture_failure
    recovery_decision = None
    def request_repair(failure):
        nonlocal recovery_decision
        if pause_is_requested():
            failure['recovery'] = {'action': 'request_researcher', 'reason': 'pause_requested'}
            return None
        if recovery_decision:
            record_outcome(competition, trial_id, recovery_decision, failure)
        save_loop_state(phase='investigating_failure', current_trial=trial_id, next_trial=trial_id)
        decision = investigate_failure(
            competition, trial_id, failure, stage='contract_execution',
            project_root=Path(load_execution_profile(competition)['project_root']),
            allow_api=allow_api, model=model, provider=provider)
        recovery_decision = decision
        if decision['action'] != 'repair_code' or pause_is_requested():
            failure['recovery'] = decision
            failure['next_action'] = decision.get('user_action') or decision.get('reason')
            return None
        save_loop_state(phase='recovering_failure', current_trial=trial_id, next_trial=trial_id)
        return {**_contract_repair_feedback(failure), 'recovery': decision}
    if saved_failure and allow_api:
        feedback = request_repair(saved_failure)
        if feedback is None:
            return saved_failure
    last_blocked: dict[str, Any] | None = None
    for attempt in range(1, CONTRACT_CODE_WRITER_ATTEMPTS + 4):
        repairing = bool(feedback and feedback.get("runtime_repair"))
        save_loop_state(
            phase="writing_model",
            current_trial=trial_id,
            next_trial=trial_id,
            code_writer_attempt=attempt,
        )
        handoff = build_contract_handoff(
            competition,
            trial_id,
            plan=plan_text,
            primary_axis=primary_axis,
            source_trial_id=code_base_trial_id,
            feedback=feedback,
            loader_sample=loader_sample,
        )
        handoff["code_base_trial_id"] = code_base_trial_id
        handoff["code_base_hashes"] = plan.get("code_base_hashes", {})
        write_contract_coding_request(competition, trial_id, handoff)

        if handoff.get('evidence_status') == 'blocked':
            return {'competition': competition, 'trial_id': trial_id,
                    'status': 'execution_evidence_blocked',
                    'issues': handoff.get('issues', []),
                    'next_action': handoff.get('next_action') or 'recover-recorded-execution-evidence',
                    'error_kind': handoff.get('error_kind'),
                    'blocked_stage': 'execution_evidence',
                    'handoff': handoff}

        if repairing:
            archive_retry_outputs(competition, trial_id, load_execution_profile(competition))

        coding = capture_failure(lambda: run_contract_code_writer(
            competition, trial_id, handoff, model=model, provider=provider, allow_api=allow_api
        ))
        if coding.get("status") != "accepted":
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"code_writer_{coding.get('status')}",
                "handoff": handoff,
                "code_writer": coding,
                "code_writer_attempt": attempt,
            }
            if attempt < CONTRACT_CODE_WRITER_ATTEMPTS and not repairing:
                feedback = {"failed_stage": "code_writer", "issues": coding.get("issues") or [], "error": coding.get("error")}
                continue
            if allow_api:
                feedback = request_repair(last_blocked)
                if feedback:
                    continue
            return last_blocked

        project_root = Path(str(load_execution_profile(competition).get("project_root", "")))
        static_issues = validate_contract_code(project_root, handoff, coding.get("changed_files") or [])
        if static_issues:
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": "code_writer_static_check_failed",
                "handoff": handoff,
                "code_writer": coding,
                "issues": static_issues,
                "code_writer_attempt": attempt,
            }
            if attempt < CONTRACT_CODE_WRITER_ATTEMPTS and not repairing:
                feedback = {"failed_stage": "static_check", "issues": static_issues}
                continue
            if allow_api:
                feedback = request_repair(last_blocked)
                if feedback:
                    continue
            return last_blocked

        if recovery_decision and recovery_decision.get('action') == 'repair_code':
            from research_agent.failure_recovery import preflight_code
            preflight = preflight_code(competition, trial_id, load_execution_profile(competition))
            if preflight['status'] != 'ready':
                last_blocked = {'competition': competition, 'trial_id': trial_id,
                                'status': 'code_writer_preflight_failed', 'preflight': preflight}
                feedback = request_repair(last_blocked)
                if feedback:
                    continue
                return last_blocked

        save_loop_state(
            phase="executing",
            current_trial=trial_id,
            next_trial=trial_id,
            code_writer_attempt=attempt,
        )
        run_options = {}
        if recovery_decision and recovery_decision.get('action') == 'repair_code':
            from research_agent.failure_recovery import related_sources
            run_options['writable_paths'] = sorted(related_sources(project_root))
        workspace_run = capture_failure(lambda: run_workspace_pipeline(
            competition, trial_id, run_now=True, allow_constant_predictions=is_baseline,
            **run_options,
        ))
        if workspace_run.get("status") == "blocked_constant_predictor":
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": "code_writer_blocked",
                "handoff": handoff,
                "code_writer": coding,
                "workspace_run": workspace_run,
                "constant_predictor_issues": workspace_run.get("constant_predictor_issues"),
                "code_writer_attempt": attempt,
            }
            if attempt < CONTRACT_CODE_WRITER_ATTEMPTS and not repairing:
                print(
                    "Predict returns the same output for every sample; asking the code writer to "
                    "actually use the input...",
                    flush=True,
                )
                feedback = {
                    "failed_stage": "predict",
                    "issues": workspace_run.get("constant_predictor_issues") or [],
                    "error": "predict() returned the same output for every sample in the holdout.",
                }
                continue
            last_blocked["feedback_ignored"] = True
            print(
                "Predict still returns the same output for every sample after a corrective retry; "
                "stopping instead of running a trial whose predictions cannot improve.",
                flush=True,
            )
            log_decision(
                competition,
                trial_id,
                decision_type="constant_predictor_blocked",
                decision="blocked",
                reason="predict() returned an identical result for every sample after a corrective retry.",
                evidence={"issues": workspace_run.get("constant_predictor_issues")},
                next_action="force_replan_next_cycle",
            )
            if allow_api:
                feedback = request_repair(last_blocked)
                if feedback:
                    continue
            return last_blocked

        if workspace_run.get("status") != "completed":
            if workspace_run.get('status')=='execution_environment_preparation_required':return workspace_run
            environment_failure=classify_execution_environment_failure(competition,trial_id,workspace_run)
            if environment_failure:return environment_failure
            last_blocked = {
                "competition": competition,
                "trial_id": trial_id,
                "status": f"workspace_run_{workspace_run.get('status')}",
                "handoff": handoff,
                "code_writer": coding,
                "workspace_run": workspace_run,
                "code_writer_attempt": attempt,
            }
            execution_failure = {"status": last_blocked["status"], "workspace_run": workspace_run}
            if allow_api:
                feedback = request_repair(last_blocked)
                if feedback:
                    continue
            return last_blocked

        metrics_collection = collect_workspace_metrics(competition, trial_id)
        if recovery_decision:
            record_outcome(competition, trial_id, recovery_decision,
                           {'status': 'completed' if metrics_collection.get('status') == 'collected'
                            else 'metrics_' + str(metrics_collection.get('status')), 'workspace_run': workspace_run})
        return {
            "competition": competition,
            "trial_id": trial_id,
            "status": "completed" if metrics_collection.get('status') == 'collected' else 'metrics_' + str(metrics_collection.get('status')),
            "handoff": handoff,
            "code_writer": coding,
            "workspace_run": workspace_run,
            "metrics_collection": metrics_collection,
            "code_writer_attempt": attempt,
        }
    return last_blocked or {"competition": competition, "trial_id": trial_id, "status": "code_writer_blocked"}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


# A blocking reason belonging to this list means the same underlying thing:
# the plan asked for a change against code that does not actually contain
# what the plan assumes (e.g. a model-family axis continued against a base
# trial that never got that family's change accepted into it). Showing more
# code context cannot fix this -- the plan itself needs to be regenerated --
# so these are handled separately from _should_retry_code_writer_block's
# "show more context and retry the same plan" path. This list only needs to
# cover the handoff's own deterministic issue codes (workspace_coding_handoff.py
# generates these itself, so the exact strings are reliable); the code
# writer's own free-text/structured blocking reasons are far less
# predictable and are handled by _should_replan_after_code_writer_mismatch's
# catch-all instead of trying to enumerate every possible phrasing here.
_PLAN_CONSISTENCY_MARKERS = [
    "plan_find_target_missing_in_base_code",
    "patch_find_not_found",
    "patch_target_missing",
]

_NON_RECOVERABLE_MARKERS = [
    "token_policy_blocked",
    "api_call_not_enabled",
    "api_error:",
    "quota",
    "insufficient_quota",
]


def _should_replan_for_plan_consistency(issues: list[Any] | None) -> bool:
    lowered = [str(item).lower() for item in issues or []]
    return any(marker in issue for issue in lowered for marker in _PLAN_CONSISTENCY_MARKERS)


def _should_replan_after_code_writer_mismatch(result: dict[str, Any]) -> bool:
    """Catch-all for code-writer blocks that are neither a known "needs more
    context" issue nor a non-recoverable one (budget/API/quota).

    The code writer's own explanation for a plan/code mismatch is free text
    (or even a structured dict) written by an LLM, so it is impractical to
    enumerate every phrasing it might use ("there is no Ridge init to patch",
    "model mismatch between delta plan and authoritative code", etc.).
    Instead: if the block wrote no files, isn't a context problem the normal
    retry already covers, and isn't a budget/API dead end, the most likely
    explanation left is that the plan itself doesn't match the base code --
    so default to regenerating the plan rather than trying to guess the
    LLM's exact wording.
    """
    if result.get("status") != "code_writer_blocked":
        return False
    code_writer = result.get("code_writer") if isinstance(result.get("code_writer"), dict) else {}
    if code_writer.get("changed_files"):
        return False
    issues = [
        str(item)
        for item in [*list(code_writer.get("blocking_issues") or []), *list(code_writer.get("issues") or [])]
    ]
    issue_text = "\n".join(issues).lower()
    if any(marker in issue_text for marker in _NON_RECOVERABLE_MARKERS):
        return False
    return not _should_retry_code_writer_block(result)


def _force_replan_same_trial(
    competition: str,
    trial_id: str,
    *,
    source_trial_id: str | None,
    model: str,
    provider: str,
    allow_api: bool,
    trial_llm_calls: int | None,
    strategy_calls_today: int | None,
) -> dict[str, Any]:
    return prepare_workspace_trial_plan(
        competition,
        trial_id,
        source_trial_id=source_trial_id,
        model=model,
        provider=provider,
        allow_api=allow_api,
        trial_llm_calls=trial_llm_calls,
        strategy_calls_today=strategy_calls_today,
        force_replan=True,
    )


_GUARDRAIL_BLOCK_MARKERS = (
    "invalid_python_syntax:",
    "local_validation_not_computed",
    "predict_script_changed_without_test_script_sync",
    "possible_fabricated_data_fallback",
    "scoring_interface_missing_function",
    "predict_script_does_not_iterate_sample_files",
    "changed_file_not_allowed",
    "forbidden_path_touched",
)


def _guardrail_block_issues(result: dict[str, Any]) -> list[str]:
    """The subset of a blocked result's issues that came from
    workspace_code_writer.py's own mechanical guardrails, as opposed to a
    missing-context reason (handled separately via expanded_snapshot)."""
    code_writer = result.get("code_writer") if isinstance(result.get("code_writer"), dict) else {}
    issues = [
        str(item)
        for item in [*list(code_writer.get("blocking_issues") or []), *list(code_writer.get("issues") or [])]
    ]
    return [issue for issue in issues if any(marker in issue.lower() for marker in _GUARDRAIL_BLOCK_MARKERS)]


def _coding_feedback_from_blocked_result(result: dict[str, Any]) -> dict[str, Any] | None:
    """Build the corrective-feedback payload rendered into the retry prompt
    (see workspace_coding_handoff.py's "## Previous Attempt Was Rejected"),
    when the block came from one of our own mechanical guardrails.

    Without this, a retry only got more base-code context (expanded_snapshot)
    -- it never actually told the model which of its own checks it had
    tripped, so a retry just reproduced the exact same mistake.
    """
    rejected_issues = _guardrail_block_issues(result)
    if not rejected_issues:
        return None
    code_writer = result.get("code_writer") if isinstance(result.get("code_writer"), dict) else {}
    return {
        "changed_files": list(code_writer.get("changed_files") or []),
        "rejected_issues": rejected_issues,
    }


def _should_retry_code_writer_block(result: dict[str, Any]) -> bool:
    if result.get("status") != "code_writer_blocked":
        return False
    code_writer = result.get("code_writer") if isinstance(result.get("code_writer"), dict) else {}
    issues = [
        str(item)
        for item in [
            *list(code_writer.get("blocking_issues") or []),
            *list(code_writer.get("issues") or []),
        ]
    ]
    issue_text = "\n".join(issues).lower()
    retriable_markers = [
        "only a compacted excerpt",
        "full authoritative file",
        "no_code_snapshot_provided",
        "exact file contents are not provided",
        "patch_only_mode_requires_exact_find_text",
        "exact target code is not visible",
        "missing code snapshot",
        "missing full code context",
        "authoritative base snapshot does not include",
        "not present in the provided authoritative base code snapshot",
        "truncated",
        "safe localized edits",
        "existing anchors",
        "exact find/replace anchors",
        "missing authoritative source for",
        "is required for patch-only mode",
        # Mechanical guardrail blocks (workspace_code_writer.py's own
        # validators) -- these are real problems in what the code writer
        # produced, not a missing-context issue, but a retry that explains
        # exactly what was flagged (see coding_feedback below) has a real
        # chance of producing compliant code, unlike blindly retrying with
        # more base-code context.
        "invalid_python_syntax:",
        "local_validation_not_computed",
        "predict_script_changed_without_test_script_sync",
        "possible_fabricated_data_fallback",
        "scoring_interface_missing_function",
        "predict_script_does_not_iterate_sample_files",
        "changed_file_not_allowed",
        "forbidden_path_touched",
    ]
    return any(marker in issue_text for marker in retriable_markers) and not any(
        marker in issue_text for marker in _NON_RECOVERABLE_MARKERS
    )


def _contract_repair_feedback(after_coding: dict[str, Any]) -> dict[str, Any]:
    context = _runtime_failure_context(after_coding)
    return {**context, "runtime_repair": True, "error": context["log_tail"] or context["error"]}


def _should_retry_after_coding_failure(after_coding: dict[str, Any]) -> bool:
    from research_agent.execution_environment import is_environment_failure
    if is_environment_failure(after_coding):return False
    status = str(after_coding.get("status") or "")
    if status not in {
        "workspace_run_failed",
        "workspace_run_incomplete_artifacts",
        "workspace_run_invalid_artifacts",
        "metrics_blocked",
        "metrics_invalid",
    }:
        return False
    workspace_run = after_coding.get("workspace_run")
    failure = workspace_run.get("failure") if isinstance(workspace_run, dict) else {}
    failure_type = str((failure or {}).get("failure_type") or "")
    return failure_type not in {"resource_cpu_memory", "resource_gpu_missing", "permission_error"}


def write_loop_trial_result(result: dict[str, Any]) -> None:
    out_dir = trial_dir(result["competition"], result["trial_id"])
    if result.get('status') == 'completed':
        profile = load_execution_profile(result['competition'])
        if profile.get('kaggle_auto_submit') is False:
            files = profile.get('artifacts', {}).get('submission') or []
            if files:
                source = Path(profile['project_root']) / files[0]
                if source.is_file():
                    out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, out_dir / 'submission.csv')
    write_text(out_dir / "auto_loop_trial.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def run_loop(args: argparse.Namespace) -> dict[str, Any]:
    if bool(getattr(args, "legacy_runtime", False)):
        return run_loop_legacy(args)
    return run_loop_langgraph(args)


def run_loop_langgraph(args: argparse.Namespace) -> dict[str, Any]:
    clear_pause_request()
    acquire_loop_lock()
    selected = trial_sequence(args.start_trial, args.max_trials)
    previous_state = load_json(STATE_PATH)
    resumable = _can_resume_graph_process(previous_state, args.competition, selected[0])
    graph_thread_id = (
        str(previous_state.get("graph_thread_id"))
        if resumable
        else f"{args.competition}:{selected[0]}:{time.time_ns()}"
    )
    save_loop_state(
        competition=args.competition,
        status="running",
        pid=os.getpid(),
        start_trial=selected[0],
        end_trial=selected[-1],
        last_completed_trial=previous_trial_id(selected[0]),
        next_trial=selected[0],
        phase="planning",
        pause_requested=False,
        error=None,
        resume_from_status=None,
        graph_runtime="langgraph",
        graph_thread_id=graph_thread_id,
    )
    settings = {
        "competition": args.competition,
        "submit": bool(args.submit),
        "kaggle_slug": args.kaggle_slug,
        "dacon_competition_id": getattr(args, "dacon_competition_id", None),
        "dacon_team_name": getattr(args, "dacon_team_name", None),
        "poll_attempts": args.poll_attempts,
        "poll_interval_seconds": args.poll_interval_seconds,
        "code_writer": bool(args.code_writer),
        "model": args.model,
        "provider": args.provider,
        "allow_api": bool(args.allow_api),
        "trial_llm_calls": args.trial_llm_calls,
        "strategy_calls_today": args.strategy_calls_today,
    }
    callbacks = WorkspaceLoopCallbacks(
        prepare_trial=lambda settings, trial: _invoke_recovery_stage(
            settings, trial, 'planning', lambda: prepare_trial_for_code(settings, trial)),
        run_trial=lambda settings, trial: _invoke_recovery_stage(
            settings, trial, 'execution', lambda: _run_trial_from_graph(settings, trial)),
        plan_successor=lambda settings, previous, trial: _invoke_recovery_stage(
            settings, trial, 'planning_next', lambda: plan_following_trial(settings, previous, trial)),
        sync_state=sync_state_db,
        save_state=save_loop_state,
        pause_requested=lambda: pause_is_requested() or (
            bool(next_trial := load_json(STATE_PATH).get("next_trial"))
            and _paper_review_pending(args.competition, next_trial)
        ),
        human_review_resolved=_human_review_resolved,
    )
    checkpoint_path = Path(
        os.environ.get(
            "RESEARCH_AGENT_GRAPH_CHECKPOINT_DB",
            str(RUNTIME_DIR / "langgraph_checkpoints.sqlite3"),
        )
    ).expanduser()
    initial = {
        "competition": args.competition,
        "selected_trials": selected,
        "duplicate_retries_left": DUPLICATE_RETRY_LIMIT if args.code_writer else 0,
        "trial_index": 0,
        "settings": settings,
        "status": "running",
        "phase": "planning",
        "current_trial": None,
        "next_trial": selected[0],
        "rows": [],
        "steps": [],
        "graph_runtime": "langgraph",
        "graph_thread_id": graph_thread_id,
    }
    with workspace_loop_checkpointer(checkpoint_path) as (checkpointer, checkpoint_backend):
        if (
            resumable
            and checkpoint_backend == "sqlite"
            and not workspace_loop_thread_has_pending_work(
                callbacks, checkpointer=checkpointer, thread_id=graph_thread_id
            )
        ):
            # The saved thread already ran to completion (or to a terminal
            # failure). Resuming it would replay that terminal result without
            # executing anything, so every restart would report the same old
            # failure, write no state, and exit -- the launcher's "running"
            # state then reconciles into a confusing process_not_running.
            # Start a fresh thread so the loop can actually make progress.
            print(
                "Saved graph thread already reached a terminal state; starting a fresh run instead of resuming...",
                flush=True,
            )
            resumable = False
            graph_thread_id = f"{args.competition}:{selected[0]}:{time.time_ns()}"
            initial["graph_thread_id"] = graph_thread_id
            save_loop_state(graph_thread_id=graph_thread_id, resume_from_status=None)
        save_loop_state(graph_checkpoint_backend=checkpoint_backend, graph_checkpoint_path=str(checkpoint_path))
        if resumable and checkpoint_backend == "sqlite":
            result = resume_workspace_loop_graph(
                callbacks,
                checkpointer=checkpointer,
                thread_id=graph_thread_id,
                resume_value=(
                    {"action": "feedback_applied"}
                    if previous_state.get("status") == "awaiting_human_review"
                    else None
                ),
            )
        else:
            result = run_workspace_loop_graph(
                initial,
                callbacks,
                checkpointer=checkpointer,
                thread_id=graph_thread_id,
            )
    response = {
        "competition": args.competition,
        "status": result.get("status") or "failed",
        "trials": list(result.get("rows") or []),
        "graph_runtime": "langgraph",
        "graph_thread_id": graph_thread_id,
        "graph_steps": list(result.get("steps") or []),
    }
    if result.get("failure_stage") == "planning_next":
        response["next_plan_status"] = (result.get("next_plan_result") or {}).get("status")
    return response


def _can_resume_graph_process(state: dict[str, Any], competition: str, start_trial: str) -> bool:
    resume_status = str(state.get("resume_from_status") or state.get("status") or "").casefold()
    return bool(
        state.get("graph_runtime") == "langgraph"
        and resume_status in {"running", "awaiting_human_review"}
        and state.get("competition") == competition
        and state.get("next_trial") == start_trial
        and state.get("graph_thread_id")
    )


def _human_review_resolved(competition: str, trial_id: str) -> bool:
    if list_pending_actions(competition, status="pending"):
        return False
    cycle = load_json(trial_dir(competition, trial_id) / "workspace_result_cycle.json")
    return cycle.get("status") in {
        "completed",
        "completed_feedback_applied",
        "completed_review_deferred",
        "already_processed",
    }


def _invoke_recovery_stage(args, trial_id, stage, invoke):
    from research_agent.failure_recovery import invoke_stage
    from research_agent.graph.workspace_loop_graph import HUMAN_REVIEW_WAIT_STATUSES
    success = set(PLANNED_STATUSES) | HUMAN_REVIEW_WAIT_STATUSES if stage != 'execution' else {'completed'}
    return invoke_stage(invoke, competition=args.competition, trial_id=trial_id, stage=stage,
                        success=success, model=args.model, provider=args.provider,
                        allow_api=args.allow_api, save_state=save_loop_state, cancelled=pause_is_requested)


def _run_trial_from_graph(args: argparse.Namespace, trial_id: str) -> dict[str, Any]:
    print(f"\n=== {args.competition} / {trial_id} ===", flush=True)
    return run_one_trial(
        args.competition,
        trial_id,
        submit=args.submit,
        kaggle_slug=args.kaggle_slug,
        dacon_competition_id=getattr(args, "dacon_competition_id", None),
        dacon_team_name=getattr(args, "dacon_team_name", None),
        poll_attempts=args.poll_attempts,
        poll_interval_seconds=args.poll_interval_seconds,
        code_writer=args.code_writer,
        model=args.model,
        provider=args.provider,
        allow_api=args.allow_api,
        trial_llm_calls=args.trial_llm_calls,
        strategy_calls_today=args.strategy_calls_today,
    )


def run_loop_legacy(args: argparse.Namespace) -> dict[str, Any]:
    clear_pause_request()
    acquire_loop_lock()
    selected = trial_sequence(args.start_trial, args.max_trials)
    save_loop_state(
        competition=args.competition,
        status="running",
        pid=os.getpid(),
        start_trial=selected[0],
        end_trial=selected[-1],
        next_trial=selected[0],
        phase="planning",
        pause_requested=False,
        graph_runtime="legacy",
    )
    rows = []
    retries_left = DUPLICATE_RETRY_LIMIT if args.code_writer else 0
    for trial_id in selected:
        successor_trial = next_trial_id(trial_id)
        print(f"\n=== {args.competition} / {trial_id} ===", flush=True)
        if args.code_writer:
            plan_result = prepare_trial_for_code(args, trial_id)
            if plan_result.get("status") not in PLANNED_STATUSES:
                rows.append({"trial_id": trial_id, "status": plan_result.get("status")})
                save_loop_state(
                    status="failed",
                    phase="planning",
                    current_trial=None,
                    next_trial=trial_id,
                    error=plan_result.get("status"),
                    pid=None,
                )
                sync_state_db(args.competition)
                return {"competition": args.competition, "status": "failed", "trials": rows}
        result = run_one_trial(
            args.competition,
            trial_id,
            submit=args.submit,
            kaggle_slug=args.kaggle_slug,
            dacon_competition_id=getattr(args, "dacon_competition_id", None),
            dacon_team_name=getattr(args, "dacon_team_name", None),
            poll_attempts=args.poll_attempts,
            poll_interval_seconds=args.poll_interval_seconds,
            code_writer=args.code_writer,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
        )
        row, retries_left = record_trial_attempt(result, trial_id, selected, retries_left)
        rows.append(row)
        if result.get("status") != "completed":
            save_loop_state(
                status="failed",
                phase="blocked",
                current_trial=None,
                next_trial=trial_id,
                error=result.get("status"),
                pid=None,
            )
            sync_state_db(args.competition)
            return {"competition": args.competition, "status": "failed", "trials": rows}
        next_plan = plan_following_trial(args, trial_id, successor_trial)
        if next_plan.get("status") not in PLANNED_STATUSES:
            sync_state_db(args.competition)
            save_loop_state(
                status="failed",
                phase="planning_next",
                current_trial=None,
                last_completed_trial=trial_id,
                next_trial=successor_trial,
                error=next_plan.get("status"),
                pid=None,
            )
            return {
                "competition": args.competition,
                "status": "failed",
                "trials": rows,
                "next_plan_status": next_plan.get("status"),
            }
        sync_state_db(args.competition)
        save_loop_state(
            status="running",
            phase="planned",
            end_trial=selected[-1],
            current_trial=None,
            last_completed_trial=trial_id,
            next_trial=successor_trial,
            error=None,
        )
        if pause_is_requested() or _paper_review_pending(args.competition, successor_trial):
            save_loop_state(
                status="paused",
                phase="planned",
                current_trial=None,
                next_trial=successor_trial,
                pid=None,
            )
            return {"competition": args.competition, "status": "paused", "trials": rows}
    final_next_trial = next_trial_id(selected[-1])
    save_loop_state(
        status="completed",
        phase="planned",
        current_trial=None,
        next_trial=final_next_trial,
        pause_requested=False,
        error=None,
        pid=None,
    )
    return {"competition": args.competition, "status": "completed", "trials": rows}


def _start_runtime_watchdog(max_runtime_seconds: float) -> threading.Timer:
    def _kill() -> None:
        print(
            f"Auto loop exceeded its {max_runtime_seconds / 60:.0f}-minute runtime cap; "
            "force-exiting so a stuck retry cannot keep billing cloud compute unbounded.",
            file=sys.stderr,
            flush=True,
        )
        try:
            save_loop_state(status="failed", current_trial=None, error="max_runtime_exceeded", pid=None)
        except Exception:
            pass
        try:
            release_loop_lock()
        except Exception:
            pass
        # os._exit, not sys.exit: this callback runs on the Timer's own
        # thread, where a raised SystemExit would only end that thread, not
        # the process the watchdog exists to stop.
        os._exit(1)

    timer = threading.Timer(max_runtime_seconds, _kill)
    timer.daemon = True
    timer.start()
    return timer


def request_pause() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    PAUSE_REQUEST_PATH.write_text(now_text() + "\n", encoding="utf-8")
    save_loop_state(pause_requested=True)
    print("Pause requested. The loop will stop after the current trial completes and the next trial plan is prepared.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a workspace experiment loop from execution_profile.yaml.")
    parser.add_argument("--competition", required=True)
    parser.add_argument("--start-trial", default="trial_001")
    parser.add_argument("--max-trials", type=int, default=1)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--kaggle-slug", default=None)
    parser.add_argument("--dacon-competition-id", dest="dacon_competition_id", default=None)
    parser.add_argument("--dacon-team-name", dest="dacon_team_name", default=None)
    parser.add_argument("--code-writer", action="store_true")
    parser.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--trial-llm-calls", type=int, default=None)
    parser.add_argument("--strategy-calls-today", type=int, default=None)
    parser.add_argument("--poll-attempts", type=int, default=5)
    parser.add_argument("--poll-interval-seconds", type=float, default=30.0)
    parser.add_argument(
        "--max-runtime-minutes",
        type=int,
        default=None,
        help=(
            "Hard wall-clock cap; the process force-exits past this regardless of what "
            "stage it is in. Defaults to RESEARCH_AGENT_MAX_RUNTIME_SECONDS env var, or 2 hours."
        ),
    )
    parser.add_argument("--request-pause", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--legacy-runtime",
        action="store_true",
        help="Use the pre-LangGraph Python loop as an emergency compatibility path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.status:
        print(json.dumps(load_json(STATE_PATH), ensure_ascii=False, indent=2))
        return 0
    if args.request_pause:
        request_pause()
        return 0
    max_runtime_seconds = (
        args.max_runtime_minutes * 60
        if args.max_runtime_minutes is not None
        else DEFAULT_MAX_RUNTIME_SECONDS
    )
    # 0 (or negative) disables the watchdog entirely -- the local installer
    # sets RESEARCH_AGENT_MAX_RUNTIME_SECONDS=0 (see installer/launcher.py)
    # since there is no per-hour cloud bill to bound on a student's own
    # machine, only cloud deployments keep the 2-hour default.
    if max_runtime_seconds > 0:
        _start_runtime_watchdog(max_runtime_seconds)
    result = run_loop(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in {"completed", "paused"} else 1


def _constant_predictor_issues(competition: str, trial_id: str) -> list[str]:
    """A predictor that answers identically for every sample is not modeling.

    Only applied once a trial builds on a previous one: the very first trial
    is legitimately allowed to be a constant submission-format baseline.
    Skipped unless the competition-level loader exists, since without it
    there is no structure-agnostic way to fetch comparable samples.

    This is the legacy path's own probe (predict_step.py); under the contract
    model it always sees a missing module and reports a probe error, which is
    filtered out below rather than treated as a finding -- harmless, since
    execution_core.run_trial already runs this exact check natively for
    contract trials. It stays here rather than branching on execution_model
    because run_one_trial calls it unconditionally as the final,
    unbypassable gate for every execution path.
    """
    path = trial_dir(competition, trial_id) / "continuation_context.json"
    try:
        continuation = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (json.JSONDecodeError, OSError):
        continuation = {}
    if not (continuation or {}).get("source_trial_id"):
        return []
    try:
        profile = load_execution_profile(competition)
    except (FileNotFoundError, ValueError):
        return []
    project_root = Path(str(profile.get("project_root", "")))
    if not (project_root / "data_loader.py").is_file():
        return []
    results = run_predict_sensitivity_probe(
        project_root,
        str(profile.get("python") or "python"),
        loader_module="data_loader",
        predict_module="predict_step",
        data_dir=_competition_data_dir(competition, project_root),
    )
    issues = evaluate_predict_sensitivity(results)
    # Probe failures (import errors, too few samples) are not evidence of a
    # constant predictor -- only the positive finding blocks.
    return [i for i in issues if i.startswith("predict_ignores_input")]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        save_loop_state(status="failed", current_trial=None, error=str(error), pid=None)
        print(f"Workspace auto loop failed: {error}", file=sys.stderr)
        raise
