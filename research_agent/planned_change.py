"""Planning requirements and the pre-training check for an intended change."""

import re
from .code_writer_evidence import INSTRUCTIONS as EXECUTION_EVIDENCE_INSTRUCTIONS


PLAN_INSTRUCTIONS = [
    *EXECUTION_EVIDENCE_INSTRUCTIONS,
    "Return change_verification with target, prerequisite, evidence_status, evidence, and check.",
    "Use strings for target and prerequisite. Evidence and check may each be a nonempty string or a list of nonempty strings.",
    "Name what should differ from the executed base pipeline (inputs, fit settings, predictions, or local evaluation). Give the prerequisite, and cite the actual input/stage or affected population that supports it.",
    "Set evidence_status to supported, unknown, or absent. If a prerequisite is absent, pick another candidate. If unknown, say what is missing and how to check it locally; never invent a count or infer runtime availability from the raw schema alone.",
    "Describe a small base-versus-candidate check on the same data before full training. For an evaluation-only change, check the evaluation protocol instead of requiring a different submission.",
    "Declare required historical symbols in source_code_requirements with trial_id and symbols. Check source_evidence catalog/observations before requiring unavailable historical facts. Inspect supplied code before editing; prospective runtime comparisons must be implemented before training, not required to have run before code writing. Use change_verification.required_capabilities to declare historical_source_inspection or training_preflight; shell/interactive inspection is not available.",
]
CODE_INSTRUCTION = (
    "If the new plan has change_verification and this workspace has a test command, implement its small "
    "base-versus-candidate comparison in the existing test entry point. Use actual inputs and the same runtime "
    "path as train/predict, with no full training. Emit exactly one line `RESEARCH_AGENT_CHANGE_CHECK changed=N checked=M` "
    "with measured integer counts for all relevant input samples or configuration/protocol units, even when N is zero. "
    "Replace a prior trial's comparison if present. For evaluation-only work count changes to the evaluation "
    "protocol, not predictions. Do not hard-code counts."
)


def verification_issue(value):
    def text(item):
        return isinstance(item, str) and bool(item.strip())

    if not isinstance(value, dict) or not all(text(value.get(key)) for key in ("target", "prerequisite")):
        return "change_verification_missing_fields"
    for key in ("evidence", "check"):
        item = value.get(key)
        if not (text(item) or isinstance(item, list) and item and all(map(text, item))):
            return "change_verification_missing_fields"
    if value.get("evidence_status") == "absent":
        return "change_verification_prerequisite_absent"
    if value.get("evidence_status") not in ("supported", "unknown"):
        return "change_verification_invalid_evidence_status"
    return None


def check_measurement(outputs):
    prefix = "RESEARCH_AGENT_CHANGE_CHECK"
    lines = [line.strip() for output in outputs for line in output.splitlines() if line.strip().startswith(prefix)]
    if len(lines) != 1:
        return {"status": "missing_or_multiple"}
    match = re.fullmatch(r"RESEARCH_AGENT_CHANGE_CHECK changed=([0-9]{1,12}) checked=([0-9]{1,12})", lines[0])
    if not match:
        return {"status": "invalid_counts"}
    changed, checked = map(int, match.groups())
    status = "invalid_counts" if not 0 <= changed <= checked or not checked else "passed" if changed else "no_effect"
    return {"status": status, "changed": changed, "checked": checked}
