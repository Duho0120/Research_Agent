from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import sqlite3
import time
import unicodedata
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from .paths import project_root


AUTH_COOKIE = "research_agent_auth"
DEFAULT_SESSION_TTL_SECONDS = 12 * 60 * 60
TEMP_PASSWORD_TTL_SECONDS = 24 * 60 * 60
RESET_SESSION_TTL_SECONDS = 10 * 60
_RECOVERY_ATTEMPTS = 5
_RECOVERY_LOCK_SECONDS = 15 * 60
_PASSWORD_ITERATIONS = 310_000
DEFAULT_DAILY_EXECUTION_LIMIT = 5
_SEOUL_TIMEZONE = ZoneInfo("Asia/Seoul")


class AuthError(ValueError):
    pass


def auth_enabled() -> bool:
    return os.environ.get("RESEARCH_AGENT_AUTH_ENABLED", "").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


def auth_db_path() -> Path:
    configured = os.environ.get("RESEARCH_AGENT_AUTH_DB", "").strip()
    return Path(configured) if configured else project_root() / "memory" / "local_auth.sqlite3"


def session_ttl_seconds() -> int:
    configured = os.environ.get("RESEARCH_AGENT_SESSION_TTL_SECONDS", "").strip()
    if not configured:
        return DEFAULT_SESSION_TTL_SECONDS
    try:
        return max(60, int(configured))
    except ValueError:
        return DEFAULT_SESSION_TTL_SECONDS


def daily_execution_limit() -> int:
    configured = os.environ.get("RESEARCH_AGENT_DAILY_EXECUTION_LIMIT", "").strip()
    if not configured:
        return DEFAULT_DAILY_EXECUTION_LIMIT
    try:
        return max(1, int(configured))
    except ValueError:
        return DEFAULT_DAILY_EXECUTION_LIMIT


class LocalAuthStore:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else auth_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def create_user(self, name: str, password: str, *, role: str = "user") -> dict[str, Any]:
        display_name, name_key = _validated_name(name)
        _validate_password(password)
        if role not in {"admin", "user"}:
            raise AuthError("지원하지 않는 사용자 역할입니다.")
        created_at = datetime.now(timezone.utc).isoformat()
        password_hash = _hash_password(password)
        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO auth_users (name, name_key, password_hash, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (display_name, name_key, password_hash, role, created_at),
                )
                user_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as error:
            raise AuthError("이미 사용 중인 이름입니다.") from error
        return {
            "user_id": user_id,
            "name": display_name,
            "role": role,
            "created_at": created_at,
        }

    def ensure_admin(self, name: str, password: str) -> dict[str, Any]:
        _, name_key = _validated_name(name)
        existing = self._user_by_name_key(name_key)
        if existing is not None:
            if existing["role"] != "admin":
                raise AuthError("운영자 이름이 이미 일반 사용자에게 사용되고 있습니다.")
            return existing
        return self.create_user(name, password, role="admin")

    def configure_admin(self, name: str, password: str) -> dict[str, Any]:
        """Create or update the single local operator account for a pilot instance."""
        display_name, name_key = _validated_name(name)
        _validate_password(password)
        create_new = False
        result: dict[str, Any] | None = None
        with self._connection() as connection:
            admins = connection.execute(
                "SELECT user_id FROM auth_users WHERE role = 'admin' ORDER BY user_id"
            ).fetchall()
            if not admins:
                create_new = True
            elif len(admins) != 1:
                raise AuthError("운영자 계정이 여러 개여서 자동 변경할 수 없습니다.")
            else:
                admin_id = int(admins[0]["user_id"])
                previous = connection.execute(
                    "SELECT name_key, password_hash FROM auth_users WHERE user_id = ?", (admin_id,)
                ).fetchone()
                duplicate = connection.execute(
                    "SELECT user_id FROM auth_users WHERE name_key = ? AND user_id != ?",
                    (name_key, admin_id),
                ).fetchone()
                if duplicate is not None:
                    raise AuthError("운영자 이름이 이미 일반 사용자에게 사용되고 있습니다.")
                connection.execute(
                    """
                    UPDATE auth_users
                    SET name = ?, name_key = ?, password_hash = ?
                    WHERE user_id = ?
                    """,
                    (display_name, name_key, _hash_password(password), admin_id),
                )
                if previous is not None and (
                    str(previous["name_key"]) != name_key
                    or not _verify_password(password, str(previous["password_hash"]))
                ):
                    connection.execute("DELETE FROM auth_sessions WHERE user_id = ?", (admin_id,))
                row = connection.execute(
                    "SELECT user_id, name, role, created_at FROM auth_users WHERE user_id = ?",
                    (admin_id,),
                ).fetchone()
                result = _public_user(row)
        if create_new:
            return self.create_user(display_name, password, role="admin")
        assert result is not None
        return result

    def _verified_user(self, name: str, password: str) -> sqlite3.Row | None:
        try:
            _, name_key = _validated_name(name)
        except AuthError:
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT user_id, name, password_hash, role, created_at FROM auth_users WHERE name_key = ?",
                (name_key,),
            ).fetchone()
        if row is None or not _verify_password(password, str(row["password_hash"])):
            return None
        return row

    def authenticate(self, name: str, password: str) -> dict[str, Any] | None:
        row = self._verified_user(name, password)
        return _public_user(row) if row is not None else None

    def login_session(self, name: str, password: str) -> str | None:
        row = self._verified_user(name, password)
        if row is None:
            return None
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT 1 FROM auth_users WHERE user_id = ? AND name_key = ? AND password_hash = ?",
                (row["user_id"], _validated_name(name)[1], row["password_hash"]),
            ).fetchone()
            return self._insert_session(connection, row["user_id"]) if current else None

    def create_session(self, user_id: int, *, ttl_seconds: int | None = None) -> str:
        with self._connection() as connection:
            return self._insert_session(connection, user_id, ttl_seconds)

    @staticmethod
    def _insert_session(connection: sqlite3.Connection, user_id: int, ttl_seconds: int | None = None) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = _session_token_hash(token)
        created_at = time.time()
        expires_at = created_at + (ttl_seconds if ttl_seconds is not None else session_ttl_seconds())
        connection.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (created_at,))
        connection.execute(
            """
            INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token_hash, user_id, created_at, expires_at),
        )
        return token

    def issue_temporary_password(self, user_id: int) -> tuple[str, str]:
        temporary = secrets.token_urlsafe(18)
        with self._connection() as connection:
            user = connection.execute(
                "SELECT name FROM auth_users WHERE user_id = ? AND role = 'user'", (user_id,),
            ).fetchone()
            if user is None:
                raise AuthError("임시 비밀번호를 발급할 유저를 찾을 수 없습니다.")
            connection.execute(
                """
                INSERT INTO password_recovery (user_id, temporary_hash, temporary_expires)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    temporary_hash = excluded.temporary_hash,
                    temporary_expires = excluded.temporary_expires,
                    reset_hash = NULL,
                    reset_expires = NULL
                """,
                (user_id, _session_token_hash(temporary), time.time() + TEMP_PASSWORD_TTL_SECONDS),
            )
        return str(user["name"]), temporary

    def begin_temporary_reset(self, name: str, temporary: str) -> str | None:
        try:
            _, name_key = _validated_name(name)
        except AuthError:
            return None
        if not temporary or len(temporary) > 128:
            return None
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._connection() as connection:
            result = connection.execute(
                """
                UPDATE password_recovery SET reset_hash = ?, reset_expires = min(temporary_expires, ?)
                WHERE user_id = (SELECT user_id FROM auth_users WHERE name_key = ? AND role = 'user')
                  AND temporary_hash = ? AND temporary_expires > ?
                """,
                (_session_token_hash(token), now + RESET_SESSION_TTL_SECONDS,
                 name_key, _session_token_hash(temporary), now),
            )
        return token if result.rowcount else None

    def set_recovery_answer(self, user_id: int, password: str, answer: str) -> None:
        answer = _normalized_answer(answer)
        if not 12 <= len(answer) <= 128:
            raise AuthError("복구 답변은 12자 이상 128자 이하로 입력해주세요.")
        if answer == _normalized_answer(password):
            raise AuthError("비밀번호와 다른 복구 답변을 입력해주세요.")
        answer_hash = _hash_password(answer)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT password_hash FROM auth_users WHERE user_id = ? AND role = 'user'", (user_id,),
            ).fetchone()
            if row is None or not _verify_password(password, row["password_hash"]):
                raise AuthError("현재 비밀번호가 올바르지 않습니다.")
            connection.execute(
                """
                INSERT INTO password_recovery (user_id, answer_hash) VALUES (?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    answer_hash = excluded.answer_hash, failures = 0, locked_until = 0
                """,
                (user_id, answer_hash),
            )

    def finish_temporary_reset(self, token: str, password: str) -> str | None:
        _validate_password(password)
        if not token or len(token) > 128:
            return None
        password_hash = _hash_password(password)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT u.user_id FROM password_recovery AS r
                JOIN auth_users AS u ON u.user_id = r.user_id
                WHERE r.reset_hash = ? AND r.reset_expires > ? AND u.role = 'user'
                """,
                (_session_token_hash(token), time.time()),
            ).fetchone()
            if row is None:
                return None
            self._replace_recovered_password(connection, row["user_id"], password_hash)
            return self._insert_session(connection, row["user_id"])

    def reset_with_answer(self, name: str, answer: str, password: str) -> str | None:
        _validate_password(password)
        answer = _normalized_answer(answer)
        try:
            _, name_key = _validated_name(name)
        except AuthError:
            return None
        if not 12 <= len(answer) <= 128:
            return None
        if _normalized_answer(password) == answer:
            raise AuthError("복구 답변과 다른 비밀번호를 입력해주세요.")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT r.* FROM password_recovery AS r JOIN auth_users AS u ON u.user_id = r.user_id
                WHERE u.name_key = ? AND u.role = 'user' AND r.answer_hash IS NOT NULL
                """,
                (name_key,),
            ).fetchone()
            now = time.time()
            if row is None or row["locked_until"] > now:
                return None
            user_id = row["user_id"]
            if not _verify_password(answer, row["answer_hash"]):
                failures = (row["failures"] if not row["locked_until"] else 0) + 1
                locked_until = now + _RECOVERY_LOCK_SECONDS if failures >= _RECOVERY_ATTEMPTS else 0
                connection.execute(
                    "UPDATE password_recovery SET failures = ?, locked_until = ? WHERE user_id = ?",
                    (failures, locked_until, user_id),
                )
                return None
            self._replace_recovered_password(connection, user_id, _hash_password(password))
            return self._insert_session(connection, user_id)

    @staticmethod
    def _replace_recovered_password(connection: sqlite3.Connection, user_id: int, password_hash: str) -> None:
        connection.execute("UPDATE auth_users SET password_hash = ? WHERE user_id = ?", (password_hash, user_id))
        connection.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))
        connection.execute(
            """
            UPDATE password_recovery SET temporary_hash = NULL, temporary_expires = NULL,
                reset_hash = NULL, reset_expires = NULL, failures = 0, locked_until = 0
            WHERE user_id = ?
            """,
            (user_id,),
        )

    def user_for_session(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        now = time.time()
        token_hash = _session_token_hash(token)
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT u.user_id, u.name, u.role, u.created_at
                FROM auth_sessions AS s
                JOIN auth_users AS u ON u.user_id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
        return _public_user(row) if row is not None else None

    def revoke_session(self, token: str) -> None:
        if not token:
            return
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (_session_token_hash(token),),
            )

    def assignment_for_user(self, user_id: int) -> str | None:
        assignments = self.assignments_for_user(user_id)
        return str(assignments[0]["competition"]) if assignments else None

    def assignments_for_user(self, user_id: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT competition, assigned_at FROM experiment_assignments WHERE user_id = ? ORDER BY assigned_at, competition",
                (int(user_id),),
            ).fetchall()
        return [
            {"competition": str(row["competition"]), "assigned_at": str(row["assigned_at"])}
            for row in rows
        ]

    def assignment_for_experiment(self, competition: str) -> dict[str, Any] | None:
        assignments = self.assignments_for_experiment(competition)
        return assignments[0] if assignments else None

    def assignments_for_experiment(self, competition: str) -> list[dict[str, Any]]:
        competition = _validated_competition(competition)
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT u.user_id, u.name, u.role, u.created_at, a.competition, a.assigned_at
                FROM experiment_assignments AS a
                JOIN auth_users AS u ON u.user_id = a.user_id
                WHERE a.competition = ?
                ORDER BY a.assigned_at, u.name_key
                """,
                (competition,),
            ).fetchall()
        return [_assignment_record(row) for row in rows]

    def assign_experiment(self, user_id: int, competition: str, *, force: bool = False) -> dict[str, Any]:
        competition = _validated_competition(competition)
        assigned_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            user = connection.execute(
                "SELECT user_id, role FROM auth_users WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()
            if user is None:
                raise AuthError("사용자를 찾을 수 없습니다.")
            if str(user["role"]) != "user":
                raise AuthError("운영자 계정에는 실험을 배정하지 않습니다.")
            current = connection.execute(
                "SELECT assigned_at FROM experiment_assignments WHERE user_id = ? AND competition = ?",
                (int(user_id), competition),
            ).fetchone()
            if current is not None:
                return {
                    "user_id": int(user_id),
                    "competition": competition,
                    "assigned_at": str(current["assigned_at"]),
                }
            try:
                connection.execute(
                    """
                    INSERT INTO experiment_assignments (user_id, competition, assigned_at)
                    VALUES (?, ?, ?)
                    """,
                    (int(user_id), competition, assigned_at),
                )
            except sqlite3.IntegrityError as error:
                raise AuthError("실험 사용 설정을 저장하지 못했습니다.") from error
        return {"user_id": int(user_id), "competition": competition, "assigned_at": assigned_at}

    def unassign_experiment(self, user_id: int, competition: str) -> bool:
        competition = _validated_competition(competition)
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM experiment_assignments WHERE user_id = ? AND competition = ?",
                (int(user_id), competition),
            )
        return cursor.rowcount > 0

    def unassign_user(self, user_id: int) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM experiment_assignments WHERE user_id = ?", (int(user_id),))

    def unassign_experiment_from_all(self, competition: str) -> None:
        competition = _validated_competition(competition)
        with self._connection() as connection:
            connection.execute("DELETE FROM experiment_assignments WHERE competition = ?", (competition,))

    def execution_quota_snapshot(self, user_id: int, *, now: datetime | None = None) -> dict[str, Any]:
        usage_date = _seoul_usage_date(now)
        limit = daily_execution_limit()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT run_count FROM daily_execution_usage WHERE user_id = ? AND usage_date = ?",
                (int(user_id), usage_date),
            ).fetchone()
        used = int(row["run_count"]) if row is not None else 0
        return {"usage_date": usage_date, "limit": limit, "used": used, "remaining": max(0, limit - used)}

    def consume_execution_quota(
        self, user_id: int, count: int, *, now: datetime | None = None
    ) -> dict[str, Any]:
        if count < 1:
            raise AuthError("실행 횟수는 1 이상이어야 합니다.")
        usage_date = _seoul_usage_date(now)
        limit = daily_execution_limit()
        updated_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT run_count FROM daily_execution_usage WHERE user_id = ? AND usage_date = ?",
                (int(user_id), usage_date),
            ).fetchone()
            used = int(row["run_count"]) if row is not None else 0
            if used + count > limit:
                return {
                    "allowed": False,
                    "usage_date": usage_date,
                    "limit": limit,
                    "used": used,
                    "remaining": max(0, limit - used),
                }
            next_used = used + count
            connection.execute(
                """
                INSERT INTO daily_execution_usage (user_id, usage_date, run_count, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, usage_date) DO UPDATE SET
                    run_count = excluded.run_count, updated_at = excluded.updated_at
                """,
                (int(user_id), usage_date, next_used, updated_at),
            )
        return {
            "allowed": True,
            "usage_date": usage_date,
            "limit": limit,
            "used": next_used,
            "remaining": limit - next_used,
        }

    def list_users_with_assignments(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT u.user_id, u.name, u.role, u.created_at,
                       a.competition, a.assigned_at
                FROM auth_users AS u
                LEFT JOIN experiment_assignments AS a ON a.user_id = u.user_id
                ORDER BY CASE u.role WHEN 'admin' THEN 0 ELSE 1 END, u.name_key
                """
            ).fetchall()
        return _group_assignment_rows(rows)

    def experiment_assignments(self) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {}
        for user in self.list_users_with_assignments():
            for assignment in user.get("competitions", []):
                competition = str(assignment["competition"])
                result.setdefault(competition, []).append({**user, **assignment})
        return result

    def catalog_snapshot(self, user_id: int, tutorial_id: str) -> dict[str, Any]:
        """Load the experiment-catalog auth state with one EFS SQLite read."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT u.user_id, u.name, u.role, u.created_at,
                       a.competition, a.assigned_at
                FROM auth_users AS u
                LEFT JOIN experiment_assignments AS a ON a.user_id = u.user_id
                ORDER BY CASE u.role WHEN 'admin' THEN 0 ELSE 1 END, u.name_key
                """
            ).fetchall()
            tutorial = connection.execute(
                "SELECT 1 FROM user_tutorials WHERE user_id = ? AND tutorial_id = ?",
                (int(user_id), tutorial_id),
            ).fetchone()
            activities = connection.execute(
                """
                SELECT event_type, actor_name, competition, created_at
                FROM catalog_activities
                ORDER BY activity_id DESC
                LIMIT 4
                """
            ).fetchall()
        users = _group_assignment_rows(rows)
        current = next((item for item in users if int(item["user_id"]) == int(user_id)), None)
        assignments = list(current.get("competitions") or []) if current else []
        by_experiment: dict[str, list[dict[str, Any]]] = {}
        for item in users:
            for assignment in item.get("competitions", []):
                by_experiment.setdefault(str(assignment["competition"]), []).append({**item, **assignment})
        return {
            "assignment": str(current.get("competition")) if current and current.get("competition") else None,
            "assignments": assignments,
            "tutorial_completed": tutorial is not None,
            "users": users,
            "experiment_assignments": by_experiment,
            "activities": [
                {
                    "event_type": str(item["event_type"]),
                    "actor_name": str(item["actor_name"]),
                    "competition": str(item["competition"]),
                    "created_at": str(item["created_at"]),
                }
                for item in activities
            ],
        }

    def record_catalog_activity(self, event_type: str, actor_name: str, competition: str) -> None:
        """Persist a small public catalog event, never chat or feedback content."""
        if event_type != "experiment_registered":
            raise AuthError("지원하지 않는 최근 활동 유형입니다.")
        clean_actor_name, _ = _validated_name(actor_name)
        competition = _validated_competition(competition)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO catalog_activities (event_type, actor_name, competition, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (event_type, clean_actor_name, competition, created_at),
            )

    def begin_execution_start(self, user_id: int, competition: str, request_id: str) -> dict[str, Any]:
        """Create one idempotent start request for a browser submission."""
        competition = _validated_competition(competition)
        request_id = _validated_execution_request_id(request_id)
        with self._connection() as connection:
            existing = connection.execute(
                """
                SELECT status, message FROM execution_start_requests
                WHERE request_id = ? AND user_id = ? AND competition = ?
                """,
                (request_id, int(user_id), competition),
            ).fetchone()
            if existing is not None:
                return {
                    "created": False,
                    "status": str(existing["status"]),
                    "message": str(existing["message"] or ""),
                }
            connection.execute(
                """
                INSERT INTO execution_start_requests
                    (request_id, user_id, competition, status, message, created_at, updated_at)
                VALUES (?, ?, ?, 'starting', '', ?, ?)
                """,
                (request_id, int(user_id), competition, datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
            )
        return {"created": True, "status": "starting", "message": ""}

    def complete_execution_start(self, request_id: str, *, status: str, message: str) -> None:
        request_id = _validated_execution_request_id(request_id)
        if status not in {"launched", "failed"}:
            raise AuthError("지원하지 않는 실행 요청 상태입니다.")
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE execution_start_requests
                SET status = ?, message = ?, updated_at = ?
                WHERE request_id = ?
                """,
                (status, str(message), datetime.now(timezone.utc).isoformat(), request_id),
            )

    def has_completed_tutorial(self, user_id: int, tutorial_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM user_tutorials WHERE user_id = ? AND tutorial_id = ?",
                (int(user_id), tutorial_id),
            ).fetchone()
        return row is not None

    def complete_tutorial(self, user_id: int, tutorial_id: str) -> None:
        completed_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO user_tutorials (user_id, tutorial_id, completed_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, tutorial_id) DO NOTHING
                """,
                (int(user_id), tutorial_id, completed_at),
            )

    def qa_unread_count(self, user_id: int, questions: list[dict[str, Any]]) -> int:
        """Return answered Q&A items that this user has not opened yet."""
        answered_ids = {
            str(item.get("question_id") or "")
            for item in questions
            if item.get("question_id") and item.get("answer")
        }
        if not answered_ids:
            return 0
        placeholders = ", ".join("?" for _ in answered_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT question_id FROM qa_answer_reads WHERE user_id = ? AND question_id IN ({placeholders})",
                (int(user_id), *sorted(answered_ids)),
            ).fetchall()
        read_ids = {str(row["question_id"]) for row in rows}
        return len(answered_ids - read_ids)

    def mark_qa_answers_read(self, user_id: int, questions: list[dict[str, Any]]) -> None:
        answered_ids = [
            str(item.get("question_id") or "")
            for item in questions
            if item.get("question_id") and item.get("answer")
        ]
        if not answered_ids:
            return
        read_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.executemany(
                """
                INSERT INTO qa_answer_reads (user_id, question_id, read_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, question_id) DO NOTHING
                """,
                [(int(user_id), question_id, read_at) for question_id in answered_ids],
            )

    def _user_by_name_key(self, name_key: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT user_id, name, role, created_at FROM auth_users WHERE name_key = ?",
                (name_key,),
            ).fetchone()
        return _public_user(row) if row is not None else None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            # WAL shared memory is unsuitable for the production EFS mount.
            if connection.execute("PRAGMA journal_mode").fetchone()[0].casefold() == "wal":
                backup_dir = self.db_path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup_path = backup_dir / f"{self.db_path.stem}-pre-rollback-{int(time.time())}-{secrets.token_hex(4)}.sqlite3"
                with closing(sqlite3.connect(backup_path)) as backup:
                    connection.backup(backup)
            mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            if mode.casefold() != "delete":
                raise AuthError("인증 DB의 안전한 저장 모드 전환에 실패했습니다.")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS auth_users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_auth_sessions_expiry
                    ON auth_sessions(expires_at);
                CREATE TABLE IF NOT EXISTS password_recovery (
                    user_id INTEGER PRIMARY KEY REFERENCES auth_users(user_id) ON DELETE CASCADE,
                    temporary_hash TEXT,
                    temporary_expires REAL,
                    reset_hash TEXT UNIQUE,
                    reset_expires REAL,
                    answer_hash TEXT,
                    failures INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS experiment_assignments (
                    user_id INTEGER NOT NULL,
                    competition TEXT NOT NULL,
                    assigned_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, competition),
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_experiment_assignments_competition
                    ON experiment_assignments(competition);
                CREATE TABLE IF NOT EXISTS daily_execution_usage (
                    user_id INTEGER NOT NULL,
                    usage_date TEXT NOT NULL,
                    run_count INTEGER NOT NULL CHECK (run_count >= 0),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, usage_date),
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS user_tutorials (
                    user_id INTEGER NOT NULL,
                    tutorial_id TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, tutorial_id),
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS qa_answer_reads (
                    user_id INTEGER NOT NULL,
                    question_id TEXT NOT NULL,
                    read_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, question_id),
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS catalog_activities (
                    activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL CHECK (event_type IN ('experiment_registered')),
                    actor_name TEXT NOT NULL,
                    competition TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_catalog_activities_recent
                    ON catalog_activities(activity_id DESC);
                CREATE TABLE IF NOT EXISTS execution_start_requests (
                    request_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    competition TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('starting', 'launched', 'failed')),
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
                );
                """
            )
            self._migrate_legacy_assignments(connection)

    @staticmethod
    def _migrate_legacy_assignments(connection: sqlite3.Connection) -> None:
        """Preserve pilot data while lifting the original one-user/one-experiment limit."""
        row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'experiment_assignments'"
        ).fetchone()
        schema = str(row["sql"] or "") if row is not None else ""
        normalized = " ".join(schema.upper().split())
        if "PRIMARY KEY (USER_ID, COMPETITION)" in normalized:
            return
        connection.execute("ALTER TABLE experiment_assignments RENAME TO experiment_assignments_legacy")
        connection.execute(
            """
            CREATE TABLE experiment_assignments (
                user_id INTEGER NOT NULL,
                competition TEXT NOT NULL,
                assigned_at TEXT NOT NULL,
                PRIMARY KEY (user_id, competition),
                FOREIGN KEY (user_id) REFERENCES auth_users(user_id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            INSERT INTO experiment_assignments (user_id, competition, assigned_at)
            SELECT user_id, competition, assigned_at FROM experiment_assignments_legacy
            """
        )
        connection.execute("DROP TABLE experiment_assignments_legacy")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_experiment_assignments_competition ON experiment_assignments(competition)"
        )


def _validated_name(name: str) -> tuple[str, str]:
    normalized = unicodedata.normalize("NFKC", str(name or "")).strip()
    normalized = " ".join(normalized.split())
    if len(normalized) < 2:
        raise AuthError("이름은 2자 이상 입력해주세요.")
    if len(normalized) > 32:
        raise AuthError("이름은 32자 이하로 입력해주세요.")
    return normalized, normalized.casefold()


def _validated_execution_request_id(value: str) -> str:
    request_id = str(value or "").strip()
    if not 16 <= len(request_id) <= 128 or not all(char.isalnum() or char in "_-" for char in request_id):
        raise AuthError("실행 요청 식별자가 올바르지 않습니다.")
    return request_id


def _seoul_usage_date(now: datetime | None = None) -> str:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(_SEOUL_TIMEZONE).date().isoformat()


def _normalized_answer(answer: str) -> str:
    return unicodedata.normalize("NFKC", answer).strip()


def _validate_password(password: str) -> None:
    if len(str(password or "")) < 6:
        raise AuthError("비밀번호는 6자 이상 입력해주세요.")
    if len(password) > 128:
        raise AuthError("비밀번호는 128자 이하로 입력해주세요.")


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS)
    return "$".join(
        [
            "pbkdf2_sha256",
            str(_PASSWORD_ITERATIONS),
            base64.urlsafe_b64encode(salt).decode("ascii"),
            base64.urlsafe_b64encode(digest).decode("ascii"),
        ]
    )


def _verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, iterations_text, salt_text, digest_text = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_text.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_text.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            str(password or "").encode("utf-8"),
            salt,
            int(iterations_text),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def _session_token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validated_competition(competition: str) -> str:
    value = str(competition or "").strip()
    if not value:
        raise AuthError("실험을 선택해주세요.")
    if len(value) > 160:
        raise AuthError("실험 ID가 너무 깁니다.")
    return value


def _public_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "user_id": int(row["user_id"]),
        "name": str(row["name"]),
        "role": str(row["role"]),
        "created_at": str(row["created_at"]),
    }


def _assignment_record(row: sqlite3.Row) -> dict[str, Any]:
    record = _public_user(row)
    record["competition"] = str(row["competition"]) if row["competition"] is not None else None
    record["assigned_at"] = str(row["assigned_at"]) if row["assigned_at"] is not None else None
    return record


def _group_assignment_rows(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    users: dict[int, dict[str, Any]] = {}
    for row in rows:
        record = _assignment_record(row)
        user_id = int(record["user_id"])
        current = users.setdefault(
            user_id,
            {
                **_public_user(row),
                "competition": None,
                "assigned_at": None,
                "competitions": [],
            },
        )
        if record.get("competition"):
            current["competitions"].append(
                {"competition": record["competition"], "assigned_at": record["assigned_at"]}
            )
    for user in users.values():
        if user["competitions"]:
            user["competition"] = str(user["competitions"][0]["competition"])
            user["assigned_at"] = str(user["competitions"][0]["assigned_at"])
    return list(users.values())
