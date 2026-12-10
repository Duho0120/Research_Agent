"""Explicit, backed-up repair of legacy next-trial insight records."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.paths import competition_memory_dir, trial_dir
from research_agent.trial_artifacts import prepare_trial_execution_facts
from research_agent.user_insight_policy import (
    insight_target_trial, mark_user_insight_applied, update_user_insight_record,
)


def repair(competition: str, *, apply: bool = False) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", competition):
        raise ValueError("Invalid competition")
    path = competition_memory_dir(competition) / "user_insights.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    changes = []
    backup = path.parent / ("insight_scope_backup_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    for row in rows:
        target = insight_target_trial(row)
        source = str(row.get("source_trial_id") or "")
        if (not target or row.get("scope") != "next_trial" or row.get("status") == "superseded"
                or row.get("target_trial") == target):
            continue
        if not re.fullmatch(r"trial_\d+", target) or not re.fullmatch(r"trial_\d+", source):
            raise ValueError("Invalid insight trial reference")
        change = {"insight_id": row["insight_id"], "old_target": row.get("target_trial"), "target": target}
        changes.append(change)
        if not apply:
            continue
        backup.mkdir(parents=True, exist_ok=True)
        if not (backup / path.name).exists():
            shutil.copy2(path, backup / path.name)
        # Keep the original evidence and any accidentally propagated attribution.
        for trial in (source, target):
            internal = trial_dir(competition, trial) / "internal"
            if internal.is_dir() and not (backup / trial).exists():
                shutil.copytree(internal, backup / trial)
        update_user_insight_record(
            competition, row["insight_id"], target_trial=target, base_trial_id=source,
            status="planned", applied_trials=[], application_check=None, result=None,
            scope_repair={"previous_record": row, "backup": str(backup)},
        )
        if (trial_dir(competition, target) / "metrics.json").is_file():
            prepare_trial_execution_facts(competition, source)
            facts = prepare_trial_execution_facts(competition, target)
            checked = mark_user_insight_applied(competition, target, facts)
            change["status"] = checked["status"]
            change["verification"] = checked["application_check"]["verification"]
        else:
            update_user_insight_record(competition, row["insight_id"], status="application_mismatch",
                                      application_check={"trial_id": target, "applied": False,
                                                         "reason": "historical_execution_evidence_missing"})
            change["status"] = "application_mismatch"
    return {"apply": apply, "changes": changes, "backup": str(backup) if apply and changes else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("competition")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(repair(args.competition, apply=args.apply), ensure_ascii=True))
