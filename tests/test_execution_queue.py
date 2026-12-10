import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent.execution_queue import ExecutionQueue, dispatch_once
from research_agent.local_auth import LocalAuthStore


class ExecutionQueueTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = LocalAuthStore(Path(directory.name) / "auth.sqlite3")
        self.users = [self.store.create_user(name, "test-password") for name in ("alpha", "beta", "gamma")]
        self.queue = ExecutionQueue(self.store)

    def enqueue(self, user_index, competition, count=1, request_id=""):
        user = self.users[user_index]
        self.store.assign_experiment(user["user_id"], competition)
        return self.queue.enqueue(user, competition, "trial_001", count, request_id)

    def status(self, user_index, competition):
        return self.queue.status(competition, self.users[user_index]["user_id"], admin=False)

    def test_two_slots_fifo_release_and_charge_only_after_start(self):
        for index, competition in enumerate(("one", "two", "three")):
            self.enqueue(index, competition)
        self.assertEqual(self.status(2, "three")["ahead"], 2)
        ecs = Mock()
        started = datetime.now(timezone.utc)
        with patch("research_agent.execution_queue.launch_ecs_experiment", side_effect=[
            {"task_arn": "tasks/one"}, {"task_arn": "tasks/two"}, {"task_arn": "tasks/three"},
        ]) as launch:
            dispatch_once(self.queue, ecs, "test")
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(self.status(2, "three")["state"], "queued")
            self.assertEqual(self.store.execution_quota_snapshot(self.users[0]["user_id"])["used"], 0)
            ecs.describe_tasks.return_value = {"tasks": [
                {"taskArn": "tasks/one", "lastStatus": "STOPPED", "startedAt": started},
                {"taskArn": "tasks/two", "lastStatus": "RUNNING", "startedAt": started},
            ]}
            dispatch_once(ExecutionQueue(self.store), ecs, "test")
            dispatch_once(self.queue, ecs, "test")
            self.assertEqual([call.args[0] for call in launch.call_args_list], ["one", "two", "three"])
            self.assertEqual(self.status(0, "one")["state"], "finished")
            self.assertEqual(self.status(2, "three")["state"], "launched")
            self.assertEqual(self.store.execution_quota_snapshot(self.users[1]["user_id"])["used"], 1)

    def test_concurrent_same_experiment_has_one_request_and_cancel_restores_quota(self):
        for user in self.users:
            self.store.assign_experiment(user["user_id"], "shared")
        with ThreadPoolExecutor(max_workers=3) as executor:
            results = list(executor.map(
                lambda user: self.queue.enqueue(user, "shared", "trial_001", 5, ""), self.users,
            ))
        self.assertEqual(sum("접수했습니다" in result for result in results), 1)
        owner = next(index for index in range(3) if self.status(index, "shared")["can_cancel"])
        request_id = self.status(owner, "shared")["id"]
        self.assertFalse(self.queue.cancel(request_id, self.users[(owner + 1) % 3]["user_id"], admin=False))
        self.assertIn("한도", self.enqueue(owner, "other"))
        self.assertTrue(self.queue.cancel(request_id, self.users[owner]["user_id"], admin=False))
        self.assertIn("접수했습니다", self.enqueue(owner, "other", 5))

    def test_ambiguous_launch_reuses_token_and_never_creates_a_third_slot(self):
        self.enqueue(0, "one")
        self.enqueue(1, "two")
        self.enqueue(2, "three")
        ecs = Mock()
        with patch("research_agent.execution_queue.launch_ecs_experiment", side_effect=[
            TimeoutError(), {"task_arn": "tasks/two"}, {"task_arn": "tasks/one"},
        ]) as launch, patch("research_agent.execution_queue.time.time", return_value=100) as now:
            with self.assertRaises(TimeoutError):
                dispatch_once(self.queue, ecs, "test")
            dispatch_once(self.queue, ecs, "test")
            self.assertEqual(self.status(2, "three")["state"], "queued")
            ecs.describe_tasks.return_value = {"tasks": []}
            now.return_value = 200
            dispatch_once(self.queue, ecs, "test")
            self.assertEqual(launch.call_args_list[0].kwargs["client_token"], launch.call_args_list[2].kwargs["client_token"])
            self.assertEqual(self.status(2, "three")["state"], "queued")
