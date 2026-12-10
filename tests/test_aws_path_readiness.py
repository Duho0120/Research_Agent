import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent import simple_yaml
from research_agent.aws_path_readiness import validate_aws_path_readiness


class AwsPathReadinessTest(unittest.TestCase):
    def test_efs_workspace_profile_is_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "demo_workspaces" / "demo"
            workspace.mkdir(parents=True)
            competition = root / "competitions" / "demo"
            competition.mkdir(parents=True)
            (competition / "workspace_source.json").write_text(json.dumps({"source_path": str(workspace)}), encoding="utf-8")
            simple_yaml.dump({"project_root": str(workspace)}, competition / "execution_profile.yaml")
            with patch("research_agent.paths.project_root", return_value=root), patch.dict("os.environ", {"RESEARCH_AGENT_STORAGE_DIR": str(root)}):
                result = validate_aws_path_readiness("demo")

            self.assertEqual("ready", result["status"])

    def test_windows_source_path_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            competition = root / "competitions" / "demo"
            competition.mkdir(parents=True)
            (competition / "workspace_source.json").write_text(json.dumps({"source_path": "C:\\\\Users\\\\USER\\\\Desktop\\\\project"}), encoding="utf-8")
            simple_yaml.dump({"project_root": "C:\\\\Users\\\\USER\\\\Desktop\\\\project"}, competition / "execution_profile.yaml")
            with patch("research_agent.paths.project_root", return_value=root), patch.dict("os.environ", {"RESEARCH_AGENT_STORAGE_DIR": "/mnt/research-agent"}):
                result = validate_aws_path_readiness("demo")

            self.assertEqual("blocked", result["status"])
            self.assertIn("execution_project_root_is_windows", result["issues"])
