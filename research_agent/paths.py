from __future__ import annotations

import os
import sys
from pathlib import Path


def _frozen_data_dir() -> Path:
    """Where a packaged .exe keeps user data.

    A double-clicked exe's cwd is whatever folder Explorer happened to be
    in, not a stable project root, so frozen builds pin data to a fixed
    per-user folder instead. Source/dev runs keep using cwd, matching the
    existing Docker/CLI behavior untouched.
    """
    base = Path(os.environ.get("USERPROFILE") or Path.home())
    data_dir = base / "ResearchAgent"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


ROOT = _frozen_data_dir() if getattr(sys, "frozen", False) else Path.cwd()


def project_root() -> Path:
    configured = os.environ.get("RESEARCH_AGENT_DATA_ROOT", "").strip()
    if configured:
        root = Path(configured).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root
    return ROOT


def bundled_resource_dir() -> Path:
    """Where read-only app resources (configs/docs templates) ship from.

    PyInstaller onefile unpacks bundled data to a temp dir named in
    sys._MEIPASS at runtime; source/dev runs just use the repo root.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) if meipass else Path.cwd()


def competition_dir(competition: str) -> Path:
    return project_root() / "competitions" / competition


def experiments_dir() -> Path:
    return project_root() / "experiments"


def experiment_dir(competition: str) -> Path:
    return experiments_dir() / competition



def trial_dir(competition: str, trial_id: str) -> Path:
    return experiment_dir(competition) / trial_id


def memory_dir() -> Path:
    return project_root() / "memory"


def competition_memory_dir(competition: str) -> Path:
    return memory_dir() / competition


def jobs_dir() -> Path:
    return project_root() / "jobs"


def competition_jobs_dir(competition: str) -> Path:
    return jobs_dir() / competition


def configs_dir() -> Path:
    return project_root() / "configs"


def competition_configs_dir(competition: str) -> Path:
    return configs_dir() / competition


def policies_dir() -> Path:
    return configs_dir() / "policies"


def submissions_dir() -> Path:
    return project_root() / "submissions"


def competition_submissions_dir(competition: str) -> Path:
    return submissions_dir() / competition


def data_dir() -> Path:
    return project_root() / "data"


def competition_data_dir(competition: str) -> Path:
    return data_dir() / competition
