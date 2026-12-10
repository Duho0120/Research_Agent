"""AWS/EFS path contract checks for registered experiments."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from . import simple_yaml
from .paths import competition_dir
from .store import write_text


_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def aws_deployment_mode() -> bool:
    return os.environ.get("RESEARCH_AGENT_DEPLOYMENT_MODE", "").strip().casefold() == "aws"


def aws_storage_root() -> Path:
    return Path(os.environ.get("RESEARCH_AGENT_STORAGE_DIR", "/mnt/research-agent")).expanduser()


def aws_workspace_path(competition: str) -> Path:
    return aws_storage_root() / "demo_workspaces" / competition


def aws_experiment_paths(competition: str) -> dict[str, str]:
    root = aws_storage_root()
    return {
        "storage_root": str(root),
        "workspace": str(aws_workspace_path(competition)),
        "data": str(aws_workspace_path(competition) / "data"),
        "outputs": str(aws_workspace_path(competition) / "outputs"),
        "trials": str(root / "experiments" / competition),
        "runtime": str(root / "runtime" / competition),
    }


def validate_aws_path_readiness(competition: str) -> dict[str, Any]:
    directory = competition_dir(competition)
    expected = aws_experiment_paths(competition)
    issues: list[str] = []
    checks: dict[str, Any] = {"expected_paths": expected}

    source = _load_json(directory / "workspace_source.json")
    source_path = str(source.get("source_path") or "")
    checks["workspace_source_path"] = source_path or None
    if source_path and not _is_aws_workspace_path(source_path, competition):
        issues.append("workspace_source_path_outside_efs")
    if _is_windows_path(source_path) and not _is_windows_path(expected["storage_root"]):
        issues.append("workspace_source_path_is_windows")

    profile_path = directory / "execution_profile.yaml"
    profile = simple_yaml.load(profile_path, default={}) if profile_path.exists() else {}
    if not isinstance(profile, dict):
        issues.append("execution_profile_invalid")
    elif not profile:
        issues.append("execution_profile_missing")
    else:
        project_root = str(profile.get("project_root") or "")
        checks["execution_project_root"] = project_root or None
        if not _is_aws_workspace_path(project_root, competition):
            issues.append("execution_project_root_outside_efs")
        if _is_windows_path(project_root) and not _is_windows_path(expected["storage_root"]):
            issues.append("execution_project_root_is_windows")

    result = {
        "competition": competition,
        "status": "ready" if not issues else "blocked",
        "issues": list(dict.fromkeys(issues)),
        "checks": checks,
        "next_action": "aws-ready" if not issues else "migrate-workspace-to-efs",
    }
    write_text(directory / "aws_path_readiness.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    markdown_lines = [
        f"# {competition} AWS Path Readiness",
        "",
        f"- status: {result['status']}",
        "",
        "## Issues",
        "",
    ]
    markdown_lines.extend(f"- {item}" for item in result["issues"] or ["None"])
    markdown_lines.append("")
    write_text(directory / "aws_path_readiness.md", "\n".join(markdown_lines))
    return result


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_windows_path(value: str) -> bool:
    return bool(_WINDOWS_ABSOLUTE.match(value.strip()))


def _is_aws_workspace_path(value: str, competition: str) -> bool:
    if not value:
        return False
    try:
        return Path(value).resolve() == aws_workspace_path(competition).resolve()
    except OSError:
        return False
