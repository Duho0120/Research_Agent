"""Per-experiment container execution contracts.

The web process never constructs an ECS command from form input. Instead,
each registered experiment owns this small, reviewable contract. The worker
always mounts the shared EFS root and addresses its files by experiment id.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import simple_yaml
from .paths import competition_dir
from .store import write_text
from .submission_policy import automatic_submission_allowed


PROFILE_NAME = "container_execution.yaml"
DEFAULT_CPU = 2048
DEFAULT_MEMORY = 4096
DEFAULT_TIMEOUT_SECONDS = 2 * 60 * 60
MAX_ECS_TRIALS_PER_REQUEST = 10
_SAFE_COMPETITION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_ALLOWED_RESOURCE_PAIRS = {(1024, 2048), (1024, 4096), (2048, 4096), (2048, 8192), (4096, 8192), (4096, 16384)}


def container_execution_path(competition: str) -> Path:
    return competition_dir(competition) / PROFILE_NAME


def default_container_execution_profile(competition: str) -> dict[str, Any]:
    """Return the safe, platform-neutral worker definition for one experiment."""
    return {
        "schema_version": "1.0",
        "competition": competition,
        "launcher": "ecs_fargate",
        "image_role": "research-agent-worker",
        "resources": {"cpu": DEFAULT_CPU, "memory": DEFAULT_MEMORY},
        "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
        "storage": {
            "root": "/mnt/research-agent",
            "workspace_relative_path": "demo_workspaces/{competition}",
            "trial_relative_path": "experiments/{competition}",
            "runtime_relative_path": "runtime/{competition}",
        },
        "command": [
            "python",
            "-B",
            "scripts/generic_workspace_auto_loop.py",
            "--competition",
            "{competition}",
            "--start-trial",
            "{trial_id}",
            "--max-trials",
            "{trial_count}",
            "--code-writer",
            "--allow-api",
        ],
        "submission_mode": "platform_default",
    }


def write_default_container_execution_profile(competition: str) -> dict[str, Any]:
    """Create the contract once; later operator edits must be preserved."""
    path = container_execution_path(competition)
    if not path.exists():
        simple_yaml.dump(default_container_execution_profile(competition), path)
    return validate_container_execution_profile(competition)


def load_container_execution_profile(competition: str) -> dict[str, Any]:
    path = container_execution_path(competition)
    if not path.exists():
        raise FileNotFoundError(f"Missing container execution profile: {path}")
    profile = simple_yaml.load(path, default={})
    if not isinstance(profile, dict):
        raise ValueError(f"Container execution profile must be a mapping: {path}")
    return profile


def validate_container_execution_profile(competition: str) -> dict[str, Any]:
    path = container_execution_path(competition)
    issues: list[str] = []
    checks: dict[str, Any] = {}
    try:
        profile = load_container_execution_profile(competition)
    except (FileNotFoundError, ValueError) as error:
        return _write_validation(competition, {"competition": competition, "status": "blocked", "issues": [str(error)], "checks": checks, "profile_path": str(path.as_posix())})

    required = ["schema_version", "competition", "launcher", "image_role", "resources", "timeout_seconds", "storage", "command", "submission_mode"]
    for field in required:
        if field not in profile:
            issues.append(f"missing_field:{field}")
    if profile.get("competition") != competition:
        issues.append("competition_mismatch")
    if not _SAFE_COMPETITION.fullmatch(competition):
        issues.append("invalid_competition_identifier")
    if profile.get("launcher") != "ecs_fargate":
        issues.append("unsupported_launcher")
    if profile.get("image_role") != "research-agent-worker":
        issues.append("unsupported_image_role")

    resources = profile.get("resources")
    if not isinstance(resources, dict):
        issues.append("resources_must_be_mapping")
    else:
        cpu, memory = resources.get("cpu"), resources.get("memory")
        checks["resource_pair"] = [cpu, memory]
        if not isinstance(cpu, int) or not isinstance(memory, int) or (cpu, memory) not in _ALLOWED_RESOURCE_PAIRS:
            issues.append("unsupported_fargate_resource_pair")

    timeout = profile.get("timeout_seconds")
    checks["timeout_seconds"] = timeout
    if not isinstance(timeout, int) or not 60 <= timeout <= 4 * 60 * 60:
        issues.append("timeout_seconds_must_be_between_60_and_14400")

    storage = profile.get("storage")
    if not isinstance(storage, dict):
        issues.append("storage_must_be_mapping")
    else:
        checks["storage_root"] = storage.get("root")
        if storage.get("root") != "/mnt/research-agent":
            issues.append("unsupported_storage_root")
        if storage.get("workspace_relative_path") != "demo_workspaces/{competition}":
            issues.append("unsupported_workspace_relative_path")
        if storage.get("trial_relative_path") != "experiments/{competition}":
            issues.append("unsupported_trial_relative_path")
        if storage.get("runtime_relative_path") != "runtime/{competition}":
            issues.append("unsupported_runtime_relative_path")

    command = profile.get("command")
    checks["command"] = command
    if command != default_container_execution_profile(competition)["command"]:
        issues.append("unsupported_worker_command")
    # Existing registered experiments used ``manual`` before the AWS runner
    # learned how to launch Kaggle submissions. Keep those contracts valid and
    # apply the platform-safe submission arguments at render time.
    if profile.get("submission_mode") not in {"manual", "platform_default", "selective"}:
        issues.append("unsupported_submission_mode")

    result = {
        "competition": competition,
        "status": "ready" if not issues else "blocked",
        "issues": list(dict.fromkeys(issues)),
        "checks": checks,
        "profile_path": str(path.as_posix()),
    }
    return _write_validation(competition, result)


def render_ecs_container_override(
    competition: str,
    *,
    user_id: int,
    trial_id: str = "trial_001",
    trial_count: int = 1,
) -> dict[str, Any]:
    """Render the exact ECS override payload without contacting AWS."""
    validation = validate_container_execution_profile(competition)
    if validation["status"] != "ready":
        raise ValueError("Container execution profile is not ready: " + ", ".join(validation["issues"]))
    if not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a positive integer")
    if not _SAFE_COMPETITION.fullmatch(trial_id) or not 1 <= trial_count <= MAX_ECS_TRIALS_PER_REQUEST:
        raise ValueError("Invalid trial request")

    profile = load_container_execution_profile(competition)
    command = [
        part.format(competition=competition, trial_id=trial_id, trial_count=trial_count)
        for part in profile["command"]
    ]
    if profile.get('submission_mode') != 'selective':
        command.extend(_platform_submission_args(competition))
    root = str(profile["storage"]["root"])
    runtime = f"{root}/{str(profile['storage']['runtime_relative_path']).format(competition=competition)}"
    return {
        'cpu': str(profile['resources']['cpu']),
        'memory': str(profile['resources']['memory']),
        "containerOverrides": [{
            "name": "research-agent",
            "command": command,
            "environment": [
                {"name": "RESEARCH_AGENT_STORAGE_DIR", "value": root},
                {"name": "RESEARCH_AGENT_DATA_ROOT", "value": root},
                {"name": "RESEARCH_AGENT_RUNTIME_DIR", "value": runtime},
                {"name": "RESEARCH_AGENT_MAX_RUNTIME_SECONDS", "value": str(profile["timeout_seconds"])},
                {"name": "RESEARCH_AGENT_WORKER_MODE", "value": "1"},
            ],
        }]
    }


def _platform_submission_args(competition: str) -> list[str]:
    """Return the safe automatic-submission flags for a registered platform.

    Kaggle permits account-level submissions without a team name, while DACON
    can enforce a daily quota and therefore remains opt-in through its existing
    dashboard control.  This is resolved at launch time so legacy registered
    container contracts inherit the fix without editing their EFS files.
    """
    try:
        execution_profile = simple_yaml.load(
            competition_dir(competition) / "execution_profile.yaml",
            default={},
        )
    except (OSError, ValueError):
        return []
    if not isinstance(execution_profile, dict):
        return []
    if not automatic_submission_allowed(competition, execution_profile):
        return []
    if str(execution_profile.get("platform") or "").casefold() != "kaggle":
        return []
    if str(execution_profile.get("submission_mode") or "").casefold() != "kaggle_cli":
        return []
    return ["--submit", "--kaggle-slug", competition]


def _write_validation(competition: str, result: dict[str, Any]) -> dict[str, Any]:
    out_dir = competition_dir(competition)
    write_text(out_dir / "container_execution_validation.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = [
        f"# {competition} Container Execution Validation",
        "",
        f"- status: {result['status']}",
        f"- profile_path: {result['profile_path']}",
        "",
        "## Issues",
        "",
    ]
    lines.extend(f"- {item}" for item in result["issues"] or ["None"])
    write_text(out_dir / "container_execution_validation.md", "\n".join(lines) + "\n")
    return result
