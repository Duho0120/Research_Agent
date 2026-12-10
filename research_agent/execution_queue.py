"""Persistent admission queue for ECS experiment runs."""

from __future__ import annotations

import logging
import secrets
import time
from datetime import datetime
from html import escape
from typing import Any
from urllib.parse import urlencode

from .container_execution import MAX_ECS_TRIALS_PER_REQUEST
from .ecs_execution import EcsExecutionError, ecs_execution_settings, launch_ecs_experiment
from .local_auth import LocalAuthStore, _seoul_usage_date, _validated_competition, daily_execution_limit

MAX_CONCURRENT_EXECUTIONS = 2
_ACTIVE = "('queued','dispatching','launched')"
_LEASE_SECONDS = 90


class ExecutionQueue:
    def __init__(self, store: LocalAuthStore):
        self.store = store
        with self.store._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS ecs_execution_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    token TEXT NOT NULL UNIQUE,
                    browser_request TEXT,
                    user_id INTEGER NOT NULL REFERENCES auth_users(user_id),
                    competition TEXT NOT NULL,
                    trial_id TEXT NOT NULL,
                    trial_count INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    task_arn TEXT,
                    lease_until REAL NOT NULL DEFAULT 0,
                    launched_at REAL,
                    charged INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT ''
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ecs_execution_active_competition
                    ON ecs_execution_queue(competition) WHERE state IN ('queued','dispatching','launched');
                CREATE UNIQUE INDEX IF NOT EXISTS ecs_execution_browser_request
                    ON ecs_execution_queue(user_id, competition, browser_request) WHERE browser_request IS NOT NULL;
            """)

    def enqueue(self, user: dict[str, Any], competition: str, trial: str, count: int, request_id: str) -> str:
        competition = _validated_competition(competition)
        if not 1 <= count <= MAX_ECS_TRIALS_PER_REQUEST or len(request_id) > 128:
            return "실행 요청 정보가 올바르지 않습니다."
        user_id = int(user["user_id"])
        with self.store._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if request_id and db.execute(
                "SELECT 1 FROM ecs_execution_queue WHERE user_id = ? AND competition = ? AND browser_request = ?",
                (user_id, competition, request_id),
            ).fetchone():
                return "이미 접수한 실행 요청입니다. 아래 상태를 확인해주세요."
            if db.execute(
                f"SELECT 1 FROM ecs_execution_queue WHERE competition = ? AND state IN {_ACTIVE}",
                (competition,),
            ).fetchone():
                return "이 실험에 이미 대기 중이거나 실행 중인 요청이 있습니다."
            if user["role"] != "admin":
                used = db.execute(
                    "SELECT run_count FROM daily_execution_usage WHERE user_id = ? AND usage_date = ?",
                    (user_id, _seoul_usage_date()),
                ).fetchone()
                reserved = db.execute(
                    f"SELECT COALESCE(SUM(trial_count), 0) FROM ecs_execution_queue "
                    f"WHERE user_id = ? AND charged = 0 AND state IN {_ACTIVE}",
                    (user_id,),
                ).fetchone()[0]
                if (used[0] if used else 0) + reserved + count > daily_execution_limit():
                    return "오늘 실행 한도를 초과했습니다. 이미 대기 중인 요청도 한도에 포함됩니다."
            db.execute(
                """
                INSERT INTO ecs_execution_queue
                    (token, browser_request, user_id, competition, trial_id, trial_count, state)
                VALUES (?, ?, ?, ?, ?, ?, 'queued')
                """,
                (secrets.token_hex(24), request_id or None, user_id, competition, trial, count),
            )
        return "실험 실행 요청을 접수했습니다. 자리가 나면 자동으로 시작합니다."

    def cancel(self, row_id: int, user_id: int, *, admin: bool) -> bool:
        with self.store._connection() as db:
            result = db.execute(
                """
                UPDATE ecs_execution_queue SET state = 'cancelled'
                WHERE id = ? AND state = 'queued' AND (user_id = ? OR ?)
                """,
                (row_id, user_id, admin),
            )
        return bool(result.rowcount)

    def status(self, competition: str, user_id: int, *, admin: bool) -> dict[str, Any]:
        with self.store._connection() as db:
            row = db.execute(
                f"""
                SELECT id, user_id, state, charged,
                       (SELECT COUNT(*) FROM ecs_execution_queue q WHERE q.state = 'queued' AND q.id < r.id) AS ahead
                FROM ecs_execution_queue r
                WHERE competition = ? AND (state IN {_ACTIVE} OR user_id = ? OR ?)
                ORDER BY (state IN {_ACTIVE}) DESC, id DESC LIMIT 1
                """,
                (competition, user_id, admin),
            ).fetchone()
        if not row:
            return {}
        state = "running" if row["state"] == "launched" and row["charged"] else row["state"]
        return {"id": row["id"], "state": state, "ahead": row["ahead"],
                "can_cancel": state == "queued" and (admin or row["user_id"] == user_id)}

    def launched(self) -> list[dict[str, Any]]:
        with self.store._connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM ecs_execution_queue WHERE state = 'launched'")]

    def managed_task_ids(self) -> set[str]:
        with self.store._connection() as db:
            return {row[0].rsplit("/", 1)[-1] for row in db.execute(
                "SELECT task_arn FROM ecs_execution_queue WHERE state = 'launched'"
            )}

    def claim(self, legacy_active: frozenset[str] = frozenset()) -> dict[str, Any] | None:
        now = time.time()
        with self.store._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM ecs_execution_queue WHERE state = 'dispatching' AND lease_until <= ? ORDER BY id LIMIT 1",
                (now,),
            ).fetchone()
            if row is None:
                occupied = db.execute(
                    "SELECT COUNT(*) FROM ecs_execution_queue WHERE state IN ('dispatching','launched')"
                ).fetchone()[0]
                if occupied + len(legacy_active) >= MAX_CONCURRENT_EXECUTIONS:
                    return None
                db.execute("""
                    UPDATE ecs_execution_queue SET state = 'cancelled'
                    WHERE state = 'queued'
                      AND EXISTS (SELECT 1 FROM auth_users u WHERE u.user_id = ecs_execution_queue.user_id AND u.role = 'user')
                      AND NOT EXISTS (SELECT 1 FROM experiment_assignments a
                                      WHERE a.user_id = ecs_execution_queue.user_id AND a.competition = ecs_execution_queue.competition)
                """)
                row = db.execute("SELECT * FROM ecs_execution_queue WHERE state = 'queued' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            if row["state"] == "queued" and row["competition"] in legacy_active:
                return None
            lease = now + _LEASE_SECONDS
            db.execute(
                "UPDATE ecs_execution_queue SET state = 'dispatching', lease_until = ? WHERE id = ?",
                (lease, row["id"]),
            )
            return dict(row) | {"lease_until": lease}

    def launch_result(self, row: dict[str, Any], *, arn: str | None = None, error: str = "") -> None:
        with self.store._connection() as db:
            db.execute(
                """
                UPDATE ecs_execution_queue SET state = ?, task_arn = ?, message = ?, launched_at = ?
                WHERE id = ? AND state = 'dispatching' AND lease_until = ?
                """,
                ("launched" if arn else "failed", arn, error, time.time(), row["id"], row["lease_until"]),
            )

    def observe(self, row_id: int, *, started: datetime | None, stopped: bool, failed: bool) -> None:
        with self.store._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT q.*, u.role FROM ecs_execution_queue q JOIN auth_users u ON u.user_id = q.user_id
                WHERE q.id = ? AND q.state = 'launched'
            """, (row_id,)).fetchone()
            if row is None:
                return
            if started and not row["charged"]:
                if row["role"] != "admin":
                    db.execute("""
                        INSERT INTO daily_execution_usage (user_id, usage_date, run_count, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(user_id, usage_date) DO UPDATE SET
                            run_count = run_count + excluded.run_count, updated_at = excluded.updated_at
                    """, (row["user_id"], _seoul_usage_date(started), row["trial_count"], started.isoformat()))
                db.execute("UPDATE ecs_execution_queue SET charged = 1 WHERE id = ?", (row_id,))
            if stopped:
                db.execute(
                    "UPDATE ecs_execution_queue SET state = ? WHERE id = ?",
                    ("failed" if failed else "finished", row_id),
                )


def dispatch_once(queue: ExecutionQueue, ecs: Any, cluster: str, legacy_active: frozenset[str] = frozenset()) -> None:
    active = queue.launched()
    if active:
        response = ecs.describe_tasks(cluster=cluster, tasks=[row["task_arn"] for row in active])
        tasks = {task["taskArn"]: task for task in response.get("tasks", [])}
        missing = {failure.get("arn") for failure in response.get("failures", []) if failure.get("reason") == "MISSING"}
        for row in active:
            task = tasks.get(row["task_arn"])
            if task:
                stopped = task["lastStatus"] == "STOPPED"
                started = task.get("startedAt")
                if stopped or (started and not row["charged"]):
                    failed = not started or any(c.get("exitCode") not in (None, 0) for c in task.get("containers", []))
                    queue.observe(row["id"], started=started, stopped=stopped, failed=failed)
            elif row["task_arn"] in missing and time.time() - row["launched_at"] > 3600:
                queue.observe(row["id"], started=None, stopped=True, failed=True)
    for _ in range(MAX_CONCURRENT_EXECUTIONS):
        row = queue.claim(legacy_active)
        if not row:
            return
        try:
            task = launch_ecs_experiment(
                row["competition"], user_id=row["user_id"], trial_id=row["trial_id"],
                trial_count=row["trial_count"], ecs_client=ecs, client_token=row["token"],
            )
        except (EcsExecutionError, ValueError) as error:
            queue.launch_result(row, error=str(error))
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code not in {"AccessDeniedException", "ClientException", "InvalidParameterException", "ClusterNotFoundException"}:
                # A timeout can occur after ECS accepted the launch. Keep the
                # slot and retry with the same ECS client token.
                raise
            queue.launch_result(row, error=str(error))
        else:
            queue.launch_result(row, arn=task["task_arn"])


def dispatch_forever(queue: ExecutionQueue, legacy_running) -> None:
    import boto3

    logger = logging.getLogger(__name__)
    settings = ecs_execution_settings()
    ecs = boto3.client("ecs", region_name=settings.region)
    while True:
        try:
            dispatch_once(queue, ecs, settings.cluster, legacy_running(ecs, settings.cluster))
        except Exception:
            logger.exception("ECS execution queue poll failed")
        time.sleep(5)


def render_queue_panel(competition: str) -> str:
    endpoint = escape("/api/execution-queue?" + urlencode({"competition": competition}))
    return f"""
<section class="panel" id="execution-queue-panel" data-endpoint="{endpoint}" style="margin-bottom:14px" hidden>
  <p id="execution-queue-status" role="status" aria-live="polite"></p>
  <button type="button" class="secondary" id="execution-queue-cancel" hidden>대기 취소</button>
</section>
<script>
(() => {{
  const panel = document.getElementById("execution-queue-panel");
  const status = document.getElementById("execution-queue-status");
  const cancel = document.getElementById("execution-queue-cancel");
  const labels = {{
    dispatching: "실험 작업을 시작하고 있습니다.",
    launched: "실험 워커를 준비하고 있습니다.",
    running: "실험 실행 중입니다.",
    finished: "실험 작업이 종료됐습니다. 아래에서 결과를 확인하세요.",
    failed: "실험 작업을 시작하지 못했거나 실행 중 오류가 발생했습니다. 아래 상태와 로그를 확인하세요.",
    cancelled: "대기 요청이 취소됐습니다.",
  }};
  let current = null;
  let cancelling = false;
  let loading = false;
  async function refresh() {{
    if (loading || document.hidden) return;
    loading = true;
    try {{
      const response = await fetch(panel.dataset.endpoint);
      if (!response.ok) return;
      const previous = current?.state;
      current = await response.json();
      const message = current.state === "queued"
        ? `대기 중 · 앞에 ${{current.ahead}}건 · 자리가 나면 자동으로 시작합니다.`
        : labels[current.state] || "";
      panel.hidden = !message;
      if (status.textContent !== message) status.textContent = message;
      cancel.hidden = !current.can_cancel;
      if ((previous === "queued" || previous === "dispatching" || previous === "launched")
          && current.state === "running") window.location.reload();
    }} catch {{
      // Keep the most recent status on a transient network failure.
    }} finally {{
      loading = false;
    }}
  }}
  cancel.addEventListener("click", async () => {{
    if (!current?.can_cancel || cancelling) return;
    cancelling = true;
    cancel.disabled = true;
    try {{
      const body = new URLSearchParams({{id: current.id, csrf: current.csrf}});
      const response = await fetch("/api/execution-queue/cancel", {{method: "POST", body}});
      if (!response.ok && response.status !== 409) throw new Error();
      await refresh();
    }} catch {{
      status.textContent = "대기 취소를 확인하지 못했습니다. 잠시 후 다시 시도해주세요.";
    }} finally {{
      cancelling = false;
      cancel.disabled = false;
    }}
  }});
  refresh();
  window.setInterval(refresh, 8000);
  document.addEventListener("visibilitychange", refresh);
}})();
</script>
"""
