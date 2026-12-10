import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent import cli_app


class LocalLoopRecoveryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, {
            "RESEARCH_AGENT_RUNTIME_DIR": str(self.root),
            "RESEARCH_AGENT_DEPLOYMENT_MODE": "local",
        })
        environment.start()
        self.addCleanup(environment.stop)

    def state(self, **updates):
        state = {"competition": "demo", "status": "starting", "pid": None,
                 "updated_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
                 "ecs_task_id": "task-456", "next_trial": "trial_005"} | updates
        cli_app.save_json_atomic(cli_app.loop_state_path(), state)
        return state

    def test_missing_pid_recovers_all_stale_local_active_states(self):
        for status in ("starting", "running", "resuming"):
            with self.subTest(status=status):
                original = self.state(status=status)
                result = cli_app._reconcile_dead_loop_process(original)
                self.assertEqual("failed", result["status"])
                self.assertEqual("process_not_started", result["error"])
                self.assertEqual(status, result["resume_from_status"])
                self.assertEqual(original["next_trial"], result["next_trial"])
                self.assertEqual(result, cli_app.load_json(cli_app.loop_state_path()))

    def test_fresh_launch_and_legacy_file_mtime_have_grace(self):
        for updated_at in (datetime.now(timezone.utc).isoformat(), None, "invalid"):
            state = self.state(updated_at=updated_at)
            self.assertEqual(state, cli_app._reconcile_dead_loop_process(state))
        old = datetime.now(timezone.utc).timestamp() - 120
        os.utime(cli_app.loop_state_path(), (old, old))
        self.assertEqual("failed", cli_app._reconcile_dead_loop_process(state)["status"])

    def test_live_lock_lease_protects_missing_pid_until_expired(self):
        state = self.state()
        lock = self.root / "auto_loop.lock"
        cli_app.save_json_atomic(lock, {"pid": 123, "expires_at_epoch": datetime.now(timezone.utc).timestamp() + 60})
        self.assertEqual(state, cli_app._reconcile_dead_loop_process(state))
        cli_app.save_json_atomic(lock, {"pid": 123, "expires_at_epoch": 1})
        self.assertEqual("failed", cli_app._reconcile_dead_loop_process(state)["status"])

    def test_cloud_worker_state_is_never_checked_as_a_local_process(self):
        with patch.dict(os.environ, {"RESEARCH_AGENT_DEPLOYMENT_MODE": "aws"}), patch.object(cli_app.os, "kill") as kill:
            for pid in (None, 123):
                state = self.state(pid=pid)
                self.assertEqual(state, cli_app._reconcile_dead_loop_process(state))
            kill.assert_not_called()

    def test_live_or_inaccessible_pid_is_not_marked_dead(self):
        state = self.state(pid=123)
        with patch.object(cli_app, "process_is_running", return_value=True):
            self.assertEqual(state, cli_app._reconcile_dead_loop_process(state))

    def test_launch_update_is_not_overwritten_by_recovery(self):
        state = self.state()
        newer = state | {"pid": 456}
        with patch.object(cli_app, "_local_loop_launch_pending", return_value=False), \
             patch.object(cli_app, "load_json", return_value=newer), \
             patch.object(cli_app, "save_json_atomic") as save:
            self.assertEqual(newer, cli_app._reconcile_dead_loop_process(state))
            save.assert_not_called()

    def test_stale_demo_does_not_block_a_new_competition_start(self):
        self.state(current_trial="trial_005", graph_thread_id="old-demo")
        with patch.object(cli_app, "_current_loop_state", return_value={}), \
             patch.object(cli_app, "_resolve_start_trial", return_value="trial_001"), \
             patch.object(cli_app, "_load_profile_safely", return_value={"platform": "local"}), \
             patch.object(cli_app.subprocess, "Popen", return_value=Mock(pid=123)), \
             patch.object(cli_app, "request_experiment_stop") as stop:
            message = cli_app.start_experiment("playground-series-s6e3")
        self.assertIn("자동 실험을 시작했습니다", message)
        stop.assert_not_called()
        result = cli_app.load_json(cli_app.loop_state_path())
        self.assertEqual("playground-series-s6e3", result["competition"])
        self.assertEqual("trial_001", result["current_trial"])
        self.assertIsNone(result["ecs_task_id"])
        self.assertNotIn("graph_thread_id", result)
        self.assertLess((datetime.now(timezone.utc)-datetime.fromisoformat(result["updated_at"])).total_seconds(), 10)
