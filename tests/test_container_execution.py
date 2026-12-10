import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent import simple_yaml
from research_agent.container_execution import (
    MAX_ECS_TRIALS_PER_REQUEST,
    render_ecs_container_override,
    validate_container_execution_profile,
    write_default_container_execution_profile,
)


class ContainerExecutionProfileTest(unittest.TestCase):
    def test_default_profile_is_ready_and_renders_one_trial_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                result = write_default_container_execution_profile("demand-forecast")
                override = render_ecs_container_override("demand-forecast", user_id=12, trial_id="trial_003", trial_count=1)

            self.assertEqual("ready", result["status"])
            self.assertTrue((root / "competitions" / "demand-forecast" / "container_execution.yaml").exists())
            command = override["containerOverrides"][0]["command"]
            self.assertIn("demand-forecast", command)
            self.assertIn("trial_003", command)
            environment = override["containerOverrides"][0]["environment"]
            self.assertIn({"name": "RESEARCH_AGENT_STORAGE_DIR", "value": "/mnt/research-agent"}, environment)
            self.assertIn({"name": "RESEARCH_AGENT_RUNTIME_DIR", "value": "/mnt/research-agent/runtime/demand-forecast"}, environment)
            self.assertIn({"name": "RESEARCH_AGENT_WORKER_MODE", "value": "1"}, environment)

    def test_profile_rejects_unknown_submission_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_default_container_execution_profile("demo")
                path = root / "competitions" / "demo" / "container_execution.yaml"
                profile = simple_yaml.load(path)
                profile["submission_mode"] = "unsupported"
                simple_yaml.dump(profile, path)
                result = validate_container_execution_profile("demo")

            self.assertEqual("blocked", result["status"])
            self.assertIn("unsupported_submission_mode", result["issues"])

    def test_override_rejects_more_than_batch_trial_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_default_container_execution_profile("demo")
                with self.assertRaisesRegex(ValueError, "Invalid trial request"):
                    render_ecs_container_override("demo", user_id=1, trial_count=MAX_ECS_TRIALS_PER_REQUEST + 1)

    def test_kaggle_profile_adds_automatic_submission_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_default_container_execution_profile("demo")
                execution_profile = root / "competitions" / "demo" / "execution_profile.yaml"
                simple_yaml.dump(
                    {"platform": "kaggle", "submission_mode": "kaggle_cli"},
                    execution_profile,
                )
                override = render_ecs_container_override("demo", user_id=1, trial_count=2)

        command = override["containerOverrides"][0]["command"]
        self.assertIn("--submit", command)
        self.assertEqual("demo", command[command.index("--kaggle-slug") + 1])


if __name__ == "__main__":
    unittest.main()
