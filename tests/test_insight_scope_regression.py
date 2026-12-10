import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.trial_artifacts import _code_files_from_saved_snapshot, _preprocessing_step_details
from research_agent.user_insight_policy import build_next_trial_user_insight_override, mark_user_insight_applied
from research_agent.interface_contract import submit_human_insight


class InsightScopeRegressionTest(unittest.TestCase):
    def test_contract_execution_can_resume_without_legacy_validation(self):
        from scripts.generic_workspace_auto_loop import _recover_completed_execution
        with tempfile.TemporaryDirectory() as tmp, patch("research_agent.paths.project_root", return_value=Path(tmp)):
            trial = Path(tmp) / "experiments/demo/trial_008"
            trial.mkdir(parents=True)
            for name, status in {"contract_coding_result": "accepted", "workspace_run": "completed",
                                 "metrics_collection": "collected"}.items():
                (trial / (name + ".json")).write_text(json.dumps({"status": status}))
            self.assertIsNotNone(_recover_completed_execution("demo", "trial_008"))
            (trial / "contract_coding_result.json").write_text(json.dumps({"status": "rejected"}))
            self.assertIsNone(_recover_completed_execution("demo", "trial_008"))
            (trial / "contract_coding_result.json").write_text(json.dumps({"status": "accepted"}))
            (trial / "workspace_run.json").write_text(json.dumps({"status": "failed"}))
            self.assertIsNone(_recover_completed_execution("demo", "trial_008"))

    def test_submission_failure_is_not_displayed_as_complete(self):
        from research_agent.web_app import _effective_trial_status, trial_status_badge
        snapshot = {"loop": {"status": "failed", "next_trial": "trial_008",
                             "error": "submission_kaggle_auth_failed"}}
        status = _effective_trial_status("trial_008", "completed", snapshot)
        self.assertEqual("submission_failed", status)
        self.assertIn("제출 오류", trial_status_badge(status))
        self.assertEqual("completed", _effective_trial_status("trial_007", "completed", snapshot))

    def test_complete_snapshot_and_actual_scaler_call_are_used(self):
        with tempfile.TemporaryDirectory() as tmp, patch("research_agent.paths.project_root", return_value=Path(tmp)):
            folder = Path(tmp) / "experiments/demo/trial_003/internal/code_snapshot"
            folder.mkdir(parents=True)
            code = "# padding\n" * 1400 + "from sklearn.preprocessing import StandardScaler, RobustScaler\nx = RobustScaler(quantile_range=(10, 90))\n"
            (folder / "model.py").write_text(code)
            files = _code_files_from_saved_snapshot({"competition": "demo", "trial_id": "trial_003"})
            self.assertEqual(code, files[0][1])
            steps = _preprocessing_step_details({}, code, code.lower(), [], [])
            self.assertEqual(["RobustScaler"], [s["operation"] for s in steps])
            self.assertEqual("(10, 90)", steps[0]["parameters"]["quantile_range"])

    def test_only_next_trial_consumes_insight_even_without_submission(self):
        with tempfile.TemporaryDirectory() as tmp, patch("research_agent.paths.project_root", return_value=Path(tmp)):
            submit_human_insight("demo", "trial_002", insight="model family")
            plan = build_next_trial_user_insight_override("demo", "trial_002", "trial_003")
            self.assertEqual("trial_003", plan["next_trial_id"])
            # A failed application is historical too, not a new instruction.
            mark_user_insight_applied("demo", "trial_003", {"primary_change_axis": "validation_review"})
            self.assertIsNone(build_next_trial_user_insight_override("demo", "trial_002", "trial_003"))
            self.assertIsNone(build_next_trial_user_insight_override("demo", "trial_003", "trial_004"))

    def test_power_transformer_is_not_mistaken_for_an_unused_scaler_import(self):
        code = "from sklearn.preprocessing import StandardScaler, PowerTransformer\nx = PowerTransformer(method='yeo-johnson')"
        steps = _preprocessing_step_details({}, code, code.lower(), [], [])
        self.assertEqual(["PowerTransformer"], [s["operation"] for s in steps])
