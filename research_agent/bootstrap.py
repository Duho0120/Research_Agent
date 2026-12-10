"""First-run setup for a packaged .exe's per-user data directory.

Only relevant when frozen (see paths.bundled_resource_dir): a dev/Docker
run already has these files sitting in its own project root and has no
need to copy anything.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .paths import bundled_resource_dir, configs_dir, policies_dir, project_root

_TEMPLATE_FILES = ("configs/allowed_space.yaml", "configs/execution_profile.example.yaml")


def ensure_local_data_dir() -> None:
    for sub in ("competitions", "experiments", "memory", "submissions", "jobs", "runs", "demo_workspaces"):
        (project_root() / sub).mkdir(parents=True, exist_ok=True)
    configs_dir().mkdir(parents=True, exist_ok=True)
    policies_dir().mkdir(parents=True, exist_ok=True)

    bundled_root = bundled_resource_dir()
    for relative in _TEMPLATE_FILES:
        _copy_if_missing(bundled_root / relative, project_root() / relative)

    bundled_policies = bundled_root / "configs" / "policies"
    if bundled_policies.is_dir():
        for source in bundled_policies.glob("*.yaml"):
            _copy_if_missing(source, policies_dir() / source.name)


def _copy_if_missing(source: Path, destination: Path) -> None:
    if destination.exists() or not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
