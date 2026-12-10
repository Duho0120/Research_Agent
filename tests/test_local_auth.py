import tempfile
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from research_agent.local_auth import AuthError, LocalAuthStore


class LocalAuthStoreTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.db_path = Path(self.temporary.name) / "auth.sqlite3"
        self.store = LocalAuthStore(self.db_path)

    def test_create_user_hashes_password_and_authenticates(self):
        user = self.store.create_user("민수", "sample-password")

        self.assertEqual("민수", user["name"])
        self.assertEqual("user", user["role"])
        self.assertNotIn("password", user)
        self.assertEqual(user["user_id"], self.store.authenticate("민수", "sample-password")["user_id"])
        self.assertIsNone(self.store.authenticate("민수", "wrong-password"))
        self.assertNotIn(b"sample-password", self.db_path.read_bytes())

    def test_names_are_unique_after_unicode_and_case_normalization(self):
        self.store.create_user("Alice", "sample-password")

        with self.assertRaisesRegex(AuthError, "이미 사용 중인 이름"):
            self.store.create_user("  ALICE  ", "another-password")

    def test_bootstrap_admin_is_idempotent(self):
        first = self.store.ensure_admin("운영자", "admin-password")
        second = self.store.ensure_admin("운영자", "different-password")

        self.assertEqual(first["user_id"], second["user_id"])
        self.assertEqual("admin", second["role"])
        self.assertIsNotNone(self.store.authenticate("운영자", "admin-password"))
        self.assertIsNone(self.store.authenticate("운영자", "different-password"))

    def test_configure_admin_renames_and_resets_the_existing_operator(self):
        original = self.store.ensure_admin("pilot-admin", "old-password")
        session = self.store.create_session(original["user_id"])

        updated = self.store.configure_admin("운영자", "local-admin")

        self.assertEqual(original["user_id"], updated["user_id"])
        self.assertEqual("운영자", updated["name"])
        self.assertIsNone(self.store.authenticate("pilot-admin", "old-password"))
        self.assertIsNotNone(self.store.authenticate("운영자", "local-admin"))
        self.assertIsNone(self.store.user_for_session(session))

    def test_session_survives_store_recreation_and_can_be_revoked(self):
        user = self.store.create_user("지수", "sample-password")
        token = self.store.create_session(user["user_id"])

        reopened = LocalAuthStore(self.db_path)
        self.assertEqual("지수", reopened.user_for_session(token)["name"])

        reopened.revoke_session(token)
        self.assertIsNone(self.store.user_for_session(token))

    def test_session_lookup_is_read_only_and_rejects_expired_sessions(self):
        user = self.store.create_user("lookup-user", "sample-password")
        valid = self.store.create_session(user["user_id"])
        expired = self.store.create_session(user["user_id"], ttl_seconds=-1)
        statements = []
        connect = sqlite3.connect

        def traced(*args, **kwargs):
            connection = connect(*args, **kwargs)
            connection.set_trace_callback(statements.append)
            return connection

        with patch("research_agent.local_auth.sqlite3.connect", side_effect=traced):
            self.assertEqual(user["user_id"], self.store.user_for_session(valid)["user_id"])
            self.assertIsNone(self.store.user_for_session(expired))
            self.assertIsNone(self.store.user_for_session("unknown-token"))
        self.assertFalse(any(sql.lstrip().upper().startswith(("DELETE", "INSERT", "UPDATE", "BEGIN")) for sql in statements))
        with self.store._connection() as db:
            self.assertEqual(2, db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0])
        self.store.create_session(user["user_id"])
        with self.store._connection() as db:
            self.assertEqual(2, db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0])

    def test_session_lookup_does_not_wait_for_an_uncommitted_writer(self):
        user = self.store.create_user("reader-user", "sample-password")
        token = self.store.create_session(user["user_id"])
        with self.store._connection() as writer:
            writer.execute("BEGIN IMMEDIATE")
            self.assertEqual(user["user_id"], self.store.user_for_session(token)["user_id"])

    def test_wal_database_is_backed_up_and_migrated_without_losing_sessions(self):
        user = self.store.create_user("journal-user", "sample-password")
        token = self.store.create_session(user["user_id"])
        with self.store._connection() as db:
            self.assertEqual("wal", db.execute("PRAGMA journal_mode=WAL").fetchone()[0])
        reopened = LocalAuthStore(self.db_path)
        with reopened._connection() as db:
            self.assertEqual("delete", db.execute("PRAGMA journal_mode").fetchone()[0])
        self.assertEqual(user["user_id"], reopened.user_for_session(token)["user_id"])
        self.assertIsNotNone(reopened.authenticate("journal-user", "sample-password"))
        backups = list((self.db_path.parent / "backups").glob("auth-pre-rollback-*.sqlite3"))
        self.assertEqual(1, len(backups))
        with closing(sqlite3.connect(backups[0])) as backup:
            self.assertEqual(1, backup.execute("SELECT COUNT(*) FROM auth_users").fetchone()[0])
            self.assertEqual(1, backup.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0])
        LocalAuthStore(self.db_path)
        self.assertEqual(1, len(list((self.db_path.parent / "backups").glob("auth-pre-rollback-*.sqlite3"))))

    def test_rejects_short_names_and_passwords(self):
        with self.assertRaisesRegex(AuthError, "이름은 2자 이상"):
            self.store.create_user("A", "sample-password")
        with self.assertRaisesRegex(AuthError, "비밀번호는 6자 이상"):
            self.store.create_user("민수", "12345")

    def test_user_can_claim_and_release_multiple_experiments(self):
        user = self.store.create_user("민수", "sample-password")

        assigned = self.store.assign_experiment(user["user_id"], "demo")

        self.assertEqual("demo", assigned["competition"])
        self.assertEqual("demo", self.store.assignment_for_user(user["user_id"]))
        self.assertEqual("민수", self.store.assignment_for_experiment("demo")["name"])
        self.store.assign_experiment(user["user_id"], "titanic")
        self.assertEqual(["demo", "titanic"], [item["competition"] for item in self.store.assignments_for_user(user["user_id"])])
        self.assertTrue(self.store.unassign_experiment(user["user_id"], "demo"))
        self.assertEqual(["titanic"], [item["competition"] for item in self.store.assignments_for_user(user["user_id"])])

    def test_experiment_can_be_used_by_multiple_users(self):
        first = self.store.create_user("민수", "sample-password")
        second = self.store.create_user("지수", "sample-password")
        self.store.assign_experiment(first["user_id"], "demo")

        self.store.assign_experiment(second["user_id"], "demo")
        self.assertEqual({"민수", "지수"}, {item["name"] for item in self.store.assignments_for_experiment("demo")})

    def test_admin_can_reassign_and_unassign_users(self):
        first = self.store.create_user("민수", "sample-password")
        second = self.store.create_user("지수", "sample-password")
        self.store.assign_experiment(first["user_id"], "demo")

        self.store.assign_experiment(second["user_id"], "demo", force=True)

        self.assertEqual("demo", self.store.assignment_for_user(first["user_id"]))
        self.assertEqual("demo", self.store.assignment_for_user(second["user_id"]))
        users = self.store.list_users_with_assignments()
        self.assertEqual({"민수", "지수"}, {item["name"] for item in users})
        self.store.unassign_user(second["user_id"])
        self.assertEqual("민수", self.store.assignment_for_experiment("demo")["name"])

    def test_legacy_single_assignment_database_is_migrated_without_losing_data(self):
        legacy_path = Path(self.temporary.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        connection.executescript(
            """
            CREATE TABLE auth_users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE experiment_assignments (
                user_id INTEGER PRIMARY KEY, competition TEXT NOT NULL UNIQUE, assigned_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
            );
            INSERT INTO auth_users VALUES (1, '기존사용자', '기존사용자', 'hash', 'user', '2026-01-01');
            INSERT INTO experiment_assignments VALUES (1, 'demo', '2026-01-01');
            """
        )
        connection.commit()
        connection.close()

        migrated = LocalAuthStore(legacy_path)
        migrated.assign_experiment(1, "second")

        self.assertEqual(["demo", "second"], [item["competition"] for item in migrated.assignments_for_user(1)])

    def test_daily_execution_quota_allows_five_runs_and_resets_on_the_next_seoul_day(self):
        user = self.store.create_user("민수", "sample-password")
        first_day = datetime(2026, 9, 25, 14, 0, tzinfo=timezone.utc)
        next_day = datetime(2026, 9, 25, 15, 0, tzinfo=timezone.utc)

        for expected_used in range(1, 6):
            result = self.store.consume_execution_quota(user["user_id"], 1, now=first_day)
            self.assertTrue(result["allowed"])
            self.assertEqual(expected_used, result["used"])
        blocked = self.store.consume_execution_quota(user["user_id"], 1, now=first_day)
        self.assertFalse(blocked["allowed"])
        self.assertEqual(0, blocked["remaining"])

        reset = self.store.execution_quota_snapshot(user["user_id"], now=next_day)
        self.assertEqual(0, reset["used"])
        self.assertEqual(5, reset["remaining"])

    def test_tutorial_completion_is_persisted_per_user(self):
        user = self.store.create_user("민수", "sample-password")

        self.assertFalse(self.store.has_completed_tutorial(user["user_id"], "experiment_catalog_v1"))
        self.store.complete_tutorial(user["user_id"], "experiment_catalog_v1")

        self.assertTrue(self.store.has_completed_tutorial(user["user_id"], "experiment_catalog_v1"))

    def test_catalog_activity_is_persisted_and_returned_with_catalog_snapshot(self):
        user = self.store.create_user("민수", "sample-password")

        self.store.record_catalog_activity("experiment_registered", user["name"], "smartphone")

        snapshot = self.store.catalog_snapshot(user["user_id"], "experiment_catalog_v1")
        self.assertEqual(
            [{
                "event_type": "experiment_registered",
                "actor_name": "민수",
                "competition": "smartphone",
                "created_at": snapshot["activities"][0]["created_at"],
            }],
            snapshot["activities"],
        )

    def test_execution_start_request_is_idempotent(self):
        user = self.store.create_user("민수", "sample-password")
        request_id = "test-start-request-0001"

        first = self.store.begin_execution_start(user["user_id"], "demo", request_id)
        second = self.store.begin_execution_start(user["user_id"], "demo", request_id)
        self.store.complete_execution_start(request_id, status="launched", message="started")
        completed = self.store.begin_execution_start(user["user_id"], "demo", request_id)

        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertEqual("starting", second["status"])
        self.assertFalse(completed["created"])
        self.assertEqual("launched", completed["status"])


if __name__ == "__main__":
    unittest.main()
