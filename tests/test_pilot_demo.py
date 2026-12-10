import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.cli_app import load_experiments
from research_agent.interface_contract import list_pending_requests, respond_to_request
from research_agent.pilot_demo import bootstrap_pilot_demo
from research_agent.state_db import default_db_path, resolve_pending_action


class PilotDemoTest(unittest.TestCase):
    def test_isolated_data_root_contains_only_pilot_experiments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pilot"
            with patch.dict(os.environ, {"RESEARCH_AGENT_DATA_ROOT": str(root)}):
                bootstrap_pilot_demo()

                experiments = load_experiments(sync=False)

                self.assertEqual(
                    ["pilot-alpha", "pilot-beta"],
                    [item["competition"] for item in experiments],
                )
                self.assertTrue(str(default_db_path()).startswith(str(root.resolve())))
                self.assertTrue((root / "pilot_manifest.json").exists())
                self.assertEqual(
                    1,
                    len(list_pending_requests("pilot-alpha", sync=False)["data"]["requests"]),
                )

    def test_bootstrap_does_not_restore_feedback_after_it_is_resolved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pilot"
            with patch.dict(os.environ, {"RESEARCH_AGENT_DATA_ROOT": str(root)}):
                bootstrap_pilot_demo()
                resolve_pending_action("pilot-alpha-pilot-feedback")

                bootstrap_pilot_demo()

                self.assertEqual(
                    [],
                    list_pending_requests("pilot-alpha", sync=False)["data"]["requests"],
                )

    def test_dummy_feedback_can_be_submitted_without_running_an_experiment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pilot"
            with patch.dict(os.environ, {"RESEARCH_AGENT_DATA_ROOT": str(root)}):
                bootstrap_pilot_demo()

                result = respond_to_request(
                    "pilot-alpha-pilot-feedback",
                    answers={"decision": "clear"},
                    free_text="화면 흐름을 확인했습니다.",
                    db_path=default_db_path(),
                )

                self.assertTrue(result["ok"])
                self.assertEqual(
                    [],
                    list_pending_requests("pilot-alpha", sync=False)["data"]["requests"],
                )
                self.assertTrue(
                    (root / "experiments" / "pilot-alpha" / "trial_001" / "feedback_application.json").exists()
                )


if __name__ == "__main__":
    unittest.main()
