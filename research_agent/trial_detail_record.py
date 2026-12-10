from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from .agents.memory import normalize_token_usage
from .paths import competition_memory_dir, trial_dir
from .store import write_text
from .trial_artifacts import read_trial_json
from .token_cost_policy import estimate_trial_cost


def _seconds_value(*values: Any) -> float | None:
    return next((float(value) for value in values
                 if isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(value) and value >= 0), None)


def resolve_execution_info(out_dir: Path, *, recorded: dict[str, Any] | None = None,
                           metrics: dict[str, Any] | None = None,
                           loop: dict[str, Any] | None = None,
                           workspace: dict[str, Any] | None = None) -> dict[str, Any]:
    recorded = recorded if recorded is not None else read_trial_json(out_dir, "trial_detail_metrics.json")
    metrics = metrics if metrics is not None else read_trial_json(out_dir, "metrics.json")
    loop = loop if loop is not None else read_trial_json(out_dir, "auto_loop_trial.json")
    workspace = workspace if workspace is not None else read_trial_json(out_dir, "workspace_run.json")
    trial = workspace.get("trial") or {}
    child = trial.get("child") or {}
    fit_seconds = _seconds_value(metrics.get("fit_seconds"), trial.get("fit_seconds"),
                                 child.get("fit_seconds"), recorded.get("fit_seconds"))
    commands = [item for item in workspace.get("command_results", []) if isinstance(item, dict)]
    training = [item.get("duration_seconds") for item in commands if item.get("stage") == "train"]
    training_seconds = _seconds_value(recorded.get("training_seconds"))
    if training and all(_seconds_value(value) is not None for value in training):
        training_seconds = sum(training)
    duration = _seconds_value(recorded.get("duration_seconds"), loop.get("duration_seconds"),
                              workspace.get("duration_seconds"))
    code_result = loop.get("code_writer") or {}
    attempt_values = [loop.get("code_writer_attempt"),
                      code_result.get("code_writer_attempt") if isinstance(code_result, dict) else None]
    attempts = [value for value in attempt_values if isinstance(value, int) and not isinstance(value, bool) and value >= 1]
    retries = next((value for value in [recorded.get("code_writer_retries")]
                    if isinstance(value, int) and not isinstance(value, bool) and value >= 0), None)
    if attempts:
        retries = max(max(attempts) - 1, retries or 0)
    return {
        "duration_seconds": duration, "fit_seconds": fit_seconds, "training_seconds": training_seconds,
        "duration_scope": (recorded.get("duration_scope") or "trial") if _seconds_value(recorded.get("duration_seconds")) is not None
        else "trial" if _seconds_value(loop.get("duration_seconds")) is not None else "pipeline",
        "code_writer_retries": retries,
        "recording_status": recorded.get("recording_status"),
        "started_at": recorded.get("started_at") or workspace.get("started_at"),
        "finished_at": None if recorded.get("recording_status") == "running" else recorded.get("finished_at") or workspace.get("finished_at"),
    }


def trial_usage_rows(competition: str, trial_id: str) -> list[dict[str, Any]]:
    path = competition_memory_dir(competition) / "token_usage.jsonl"
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or row.get("trial_id") != trial_id:
                continue
            if row.get("competition", competition) != competition:
                continue
            raw = row.get("raw_usage") or {}
            raw = raw if isinstance(raw, dict) else {}
            normalized = normalize_token_usage(raw)
            item = {**row, **{key: row.get(key) if row.get(key) is not None else value
                              for key, value in normalized.items()}}
            details = raw.get("input_tokens_details") or raw.get("prompt_tokens_details") or {}
            item["cached_input_tokens"] = details.get("cached_tokens") if isinstance(details, dict) else None
            item["cache_write_tokens"] = details.get("cache_write_tokens") if isinstance(details, dict) else None
            rows.append(item)
    return rows


def write_trial_detail_record(competition: str, trial_id: str, *, out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or trial_dir(competition, trial_id)
    prior = read_trial_json(out_dir, "trial_detail_metrics.json")
    loop = read_trial_json(out_dir, "auto_loop_trial.json")
    metrics = read_trial_json(out_dir, "metrics.json")
    coding = read_trial_json(out_dir, "contract_coding_result.json") or read_trial_json(out_dir, "workspace_coding_result.json")
    rows = trial_usage_rows(competition, trial_id)
    coding_calls = sum(row.get("call_type") in {"code_writing", "workspace_code_writing"} for row in rows)
    execution = resolve_execution_info(out_dir, recorded=prior, metrics=metrics, loop=loop)
    retries = execution["code_writer_retries"]
    if coding_calls:
        retries = max(coding_calls - 1, retries or 0)
    result = {
        **prior, "schema_version": "1.0", "competition": competition, "trial_id": trial_id,
        **execution,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "token_usage": rows,
        "cost_estimate": estimate_trial_cost(rows, prior.get("cost_estimate")),
        "code_writer_retries": retries,
        "changed_files": coding.get("changed_files") or [],
    }
    write_text(out_dir / "internal" / "trial_detail_metrics.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def track_trial_run(path_resolver: Callable[[str, str], Path]):
    """Measure execution and submission; planning calls keep their own token attribution."""
    def decorate(function):
        @wraps(function)
        def wrapped(competition, trial_id, *args, **kwargs):
            started = time.monotonic()
            started_at = datetime.now(timezone.utc).isoformat()
            out_dir = None
            try:
                out_dir = path_resolver(competition, trial_id)
                record = read_trial_json(out_dir, "trial_detail_metrics.json")
                record.update({"recording_status": "running", "started_at": started_at, "finished_at": None})
                write_text(out_dir / "internal" / "trial_detail_metrics.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            except OSError as error:
                print(f"Trial detail start recording unavailable: {type(error).__name__}", flush=True)
            outcome = "interrupted"
            try:
                result = function(competition, trial_id, *args, **kwargs)
                outcome = str(result.get("status") or "finished") if isinstance(result, dict) else "finished"
                return result
            finally:
                duration = time.monotonic() - started
                try:
                    out_dir = out_dir or path_resolver(competition, trial_id)
                    record = write_trial_detail_record(competition, trial_id, out_dir=out_dir)
                    runs = list(record.get("execution_runs") or [])
                    runs.append({"started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
                                 "duration_seconds": round(duration, 3)})
                    record["execution_runs"] = runs
                    record["duration_seconds"] = round(sum(item["duration_seconds"] for item in runs), 3)
                    record["duration_scope"] = "trial"
                    record["finished_at"] = runs[-1]["finished_at"]
                    record["recording_status"] = outcome
                    write_text(out_dir / "internal" / "trial_detail_metrics.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                except OSError as error:
                    print(f"Trial detail recording unavailable: {type(error).__name__}", flush=True)
        return wrapped
    return decorate
