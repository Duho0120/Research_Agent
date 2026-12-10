from __future__ import annotations

import hashlib
import json
from typing import Any

from .code_snapshot import load_trial_code_snapshot
from .paths import trial_dir
from .store import read_text


def load_code_base_contract(competition: str, trial_id: str) -> dict[str, Any]:
    path = trial_dir(competition, trial_id) / "internal" / "planned_code_base.json"
    try:
        value = json.loads(read_text(path, default="{}"))
    except json.JSONDecodeError:
        return {"code_base_contract_issue": "invalid_planned_code_base"}
    if path.exists() and (not isinstance(value, dict) or "code_base_trial_id" not in value):
        return {"code_base_contract_issue": "invalid_planned_code_base"}
    return value if isinstance(value, dict) and "code_base_trial_id" in value else {}


def code_base_contract(competition: str, base_trial_id: str | None) -> dict[str, Any]:
    files = load_trial_code_snapshot(trial_dir(competition, base_trial_id)) if base_trial_id else []
    return {
        "code_base_trial_id": base_trial_id,
        "code_base_hashes": {name: hashlib.sha256(source.encode("utf-8")).hexdigest() for name, source in files},
    }


def select_code_base(plan: dict[str, Any], fallback: dict[str, Any]) -> str | None:
    # A frozen None denotes a first trial, not permission to adopt a later recommendation.
    if "code_base_trial_id" in plan:
        return str(plan["code_base_trial_id"]) if plan["code_base_trial_id"] else None
    return str(fallback.get("recommended_base_trial") or plan.get("source_trial_id") or "") or None


def validate_code_base(competition: str, trial_id: str, plan: dict[str, Any]) -> list[str]:
    if plan.get("code_base_contract_issue"):
        return [str(plan["code_base_contract_issue"])]
    if "code_base_trial_id" not in plan:
        return []
    base = plan.get("code_base_trial_id")
    expected = plan.get("code_base_hashes") or {}
    if (base is not None and not isinstance(base, str)) or not isinstance(expected, dict):
        return ["invalid_planned_code_base"]
    if base == trial_id:
        return ["code_base_is_current_trial"]
    if base and not expected:
        return ["planned_code_base_missing_snapshot"]
    actual = code_base_contract(competition, base)["code_base_hashes"]
    return [f"planned_code_base_changed:{name}" for name, digest in expected.items() if actual.get(name) != digest]
