"""Researcher-facing execution progress.

Built from execution_core's observation journal
(internal/execution_observation.json, see execution_core/observation.py and
contract_execution.py), not a raw process log tail. A plan stage's status
here means "an event actually confirms this stage ran" -- not "the plan says
this happens eventually" and not a number the framework never measured.

Returns None when no trial has run under the journal yet (a legacy or
Kaggle/DACON competition, or any trial from before this existed), so the
caller keeps its existing log-tail panel unchanged for everything else.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from .paths import trial_dir

def render_execution_progress(competition: str, trial_id: str | None, *, observation: dict | None = None) -> str | None:
    if not competition or not trial_id:
        return None
    out_dir = trial_dir(competition, str(trial_id))
    observation = observation if observation is not None else _read_json(out_dir / "internal" / "execution_observation.json")
    if not observation:
        return None
    from .progress_timeline import render_timeline
    status = str(observation.get('status') or 'running')
    label = {'running':'실행 중','completed':'완료','failed':'실패','interrupted':'중단','stopped':'중단','paused':'중단'}.get(status,status)
    if status=='failed' and (observation.get('last_event',{}).get('details') or {}).get('error')=='execution_environment_preparation_required':label='환경 준비 필요'
    return (f'<section class="progress-panel execution-progress-panel" data-attempt-status="{escape(status)}">'
            '<h2>진행 로그</h2>'
            f'<p class="execution-progress-attempt">{escape(label)}</p>'
            + render_timeline(observation) + '</section>')


def _tail(path: Any, limit: int = 2000) -> str:
    if not path:
        return ""
    try:
        with Path(str(path)).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-limit*4))
            text = stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ""
    return text[-limit:]


def _pipeline_summary(observation: dict[str, Any]) -> dict[str, Any]:
    # Read from this attempt's own directory, not the workspace's outputs/ --
    # that file is a single shared location the *next* trial's run
    # overwrites, so it is only ever correct for whichever trial ran last.
    # The attempt directory is unique per trial (and per retry) and is never
    # touched again once written, so it stays correct for history.
    attempt_directory = observation.get("attempt_directory")
    if not attempt_directory:
        return {}
    return _read_json(Path(str(attempt_directory)) / "pipeline_summary.json")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}
