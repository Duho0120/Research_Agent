import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent.ecs_execution import EcsExecutionError, ecs_execution_settings, launch_ecs_experiment
from research_agent import web_app


class EcsExecutionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        environment = patch.dict("os.environ", {
            "RESEARCH_AGENT_RUNTIME_DIR": str(root / "runtime"),
            "RESEARCH_AGENT_STORAGE_DIR": str(root),
        })
        environment.start()
        self.addCleanup(environment.stop)

    def _environment(self):
        return {
            "RESEARCH_AGENT_ECS_EXECUTION_ENABLED": "1",
            "RESEARCH_AGENT_ECS_CLUSTER": "research-agent-cluster",
            "RESEARCH_AGENT_ECS_WORKER_TASK_DEFINITION": "research-agent-worker",
            "RESEARCH_AGENT_ECS_SUBNETS": "subnet-a, subnet-b",
            "RESEARCH_AGENT_ECS_SECURITY_GROUPS": "sg-worker",
            "RESEARCH_AGENT_ECS_ASSIGN_PUBLIC_IP": "ENABLED",
            "AWS_REGION": "ap-northeast-2",
        }

    def test_launch_uses_the_registered_container_override(self):
        client = Mock()
        client.run_task.return_value = {"tasks": [{"taskArn": "arn:aws:ecs:region:account:task/cluster/task-123"}]}
        with patch.dict("os.environ", self._environment(), clear=False), patch(
            "research_agent.ecs_execution.render_ecs_container_override", return_value={"containerOverrides": [{"name": "research-agent"}]}
        ) as render:
            result = launch_ecs_experiment("demo", user_id=7, trial_id="trial_002", trial_count=1, ecs_client=client)

        self.assertEqual("task-123", result["task_id"])
        render.assert_called_once_with("demo", user_id=7, trial_id="trial_002", trial_count=1)
        self.assertEqual("research-agent-worker", client.run_task.call_args.kwargs["taskDefinition"])
        self.assertEqual(["subnet-a", "subnet-b"], client.run_task.call_args.kwargs["networkConfiguration"]["awsvpcConfiguration"]["subnets"])

    def test_settings_reject_invalid_public_ip_mode(self):
        environment = self._environment() | {"RESEARCH_AGENT_ECS_ASSIGN_PUBLIC_IP": "sometimes"}
        with patch.dict("os.environ", environment, clear=False):
            with self.assertRaisesRegex(EcsExecutionError, "ENABLED 또는 DISABLED"):
                ecs_execution_settings()

    def test_web_start_reports_the_worker_task_id(self):
        with patch.object(web_app, "app_state", return_value={"snapshot": {"next_trial": "trial_004"}}), patch.object(
            web_app, "launch_ecs_experiment", return_value={"task_id": "task-456", "task_arn": "arn:task-456"}
        ) as launch:
            message = web_app.start_aws_experiment("demo", {"user_id": 7}, 2)

        self.assertIn("AWS 실험 작업을 시작했습니다.", message)
        self.assertIn("trial_004", message)
        self.assertIn("task-456", message)
        launch.assert_called_once_with("demo", user_id=7, trial_id="trial_004", trial_count=2)


if __name__ == "__main__":
    unittest.main()
