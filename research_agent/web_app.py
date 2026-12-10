from __future__ import annotations

from .runtime_repair import runtime_failure_context, saved_execution_failure, saved_repair_blockers
from .trial_artifacts import read_trial_json

import hashlib
import html
import hmac
import http.cookies
import json
import os
import re
import secrets
import threading
import time
import zipfile
from .experiment_control_view import render_control_history
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from .cli_app import (
    _artifact_locations,
    _best_label,
    _compact_cell,
    _compact_score,
    _current_loop_state,
    _filesystem_topic,
    _format_insight_plan_message,
    _infer_schema_from_data,
    _keep_latest_user_insight,
    _latest_user_insight,
    _loop_failure_is_stale,
    _load_profile_safely,
    _normalize_competition_id,
    _objective_for_metric,
    _normalize_workspace_source_path,
    _propose_new_experiment_settings,
    _sqlite_trial_artifact_lines_by_trial,
    _sqlite_trial_rows,
    check_dacon_submission_limit,
    delete_experiment,
    experiment_snapshot,
    load_catalog_experiments,
    load_experiments,
    render_sqlite_trial_detail,
    render_snapshot,
    request_experiment_stop,
    select_competition,
    selected_competition,
    set_dacon_submission_limit_override,
    dacon_auto_submit_allowed,
    competition_loop_state_path,
    loop_state_path,
    load_json,
    save_json_atomic,
    refresh_dacon_competition_docs,
    set_dacon_auto_submit,
    set_dacon_team_name,
    start_experiment,
    submit_trial_manually,
)
from .chat_history import (
    answer_chat_question,
    chat_history_snapshot,
    start_new_chat,
)
from .container_execution import MAX_ECS_TRIALS_PER_REQUEST
from .competition_links import competition_page_url
from .interface_contract import respond_to_request, submit_human_insight
from .local_credentials import CREDENTIAL_FIELDS, credentials_status, needs_onboarding, save_credentials, set_credentials_environ
from .local_auth import AUTH_COOKIE, RESET_SESSION_TTL_SECONDS, AuthError, LocalAuthStore, auth_enabled
from .paths import competition_dir, project_root, trial_dir
from .operator_view import render_operator_content
from .paper_review_bridge import render_review_page, review_root
from .qa_bot import answer_question as qa_answer_question
from .qa_bot import list_questions as qa_list_questions, poll_replies as qa_poll_replies, send_question as qa_send_question
from .state_db import default_db_path, state_db_connection
from .state_db_sync import sync_state_db
from .trial_detail_view import render_trial_detail_popup
from .trial_ranking import get_trial_ranking, ranking_display
from .submission_policy import submission_is_held
from .announcements import MAX_BODY_BYTES, MAX_IMAGE_BYTES, NoticeError, notice_store
from .announcements_view import NOTICE_CSS, NOTICE_JS, notice_bell, notice_content, notice_inbox, notice_preview
from .workspace_preparer import prepare_workspace, refresh_workspace_inventory
from .user_insight_policy import (
    latest_user_insight_record,
    update_user_insight_record,
    user_insight_target_trial_ids,
    user_insight_trial_records,
)
from .aws_path_readiness import aws_deployment_mode, validate_aws_path_readiness
from .ecs_execution import EcsExecutionError, launch_ecs_experiment
from .execution_queue import ExecutionQueue, dispatch_forever, render_queue_panel


EXPERIMENT_CATALOG_TUTORIAL_ID = "experiment_catalog_v1"
EXPERIMENT_DASHBOARD_TUTORIAL_ID = "experiment_dashboard_v1"
_execution_queue: ExecutionQueue | None = None
_RESET_COOKIE = "research_agent_password_reset"
_ANSWER_COOKIE = "research_agent_recovery_form"
_RECOVERY_QUESTION = "나만 아는 복구 문구는 무엇인가요?"
_EXPERIMENTS_CACHE_TTL_SECONDS = 15.0
_experiments_cache: tuple[float, list[dict[str, Any]]] | None = None
_experiments_cache_lock = threading.Lock()
_experiments_load_lock = threading.Lock()
_experiments_cache_generation = 0
_dashboard_warmup_lock = threading.Lock()
_dashboard_warmup_running = False
_dashboard_warmup_last: dict[str, float] = {}
_APP_STATE_CACHE_IDLE_TTL_SECONDS = 30.0
_APP_STATE_CACHE_ACTIVE_TTL_SECONDS = 8.0
_app_state_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_app_state_cache_lock = threading.Lock()
_app_state_load_locks: dict[str, threading.Lock] = {}
_app_state_load_locks_lock = threading.Lock()
_trial_table_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_trial_table_cache_lock = threading.Lock()
_TRIAL_TABLE_CACHE_TTL_SECONDS = 30.0
_local_auth_store: LocalAuthStore | None = None
_local_auth_config: tuple[str, str, str] | None = None
_local_auth_lock = threading.Lock()


def app_state(*, sync: bool = False, competition: str | None = None, fresh: bool = False) -> dict[str, Any]:
    competition = competition or selected_competition()
    if not (sync or fresh):
        cached = _cached_app_state(competition)
        if cached is not None:
            return cached
    # Several browser calls can arrive together after a page transition.  One
    # EFS-backed status read is enough; the other requests reuse its result.
    with _app_state_load_locks_lock:
        load_lock = _app_state_load_locks.setdefault(competition, threading.Lock())
    with load_lock:
        if not (sync or fresh):
            cached = _cached_app_state(competition)
            if cached is not None:
                return cached
        try:
            snapshot = experiment_snapshot(competition, sync=sync)
            ok = True
            error = None
            pending_requests = list(snapshot.pop("pending_requests", []) or [])
        except Exception as exc:
            snapshot = {
                "competition": competition,
                "topic": competition,
                "state": "상태 확인 실패",
                "latest": {},
                "best": {},
                "pending_request_count": 0,
            }
            ok = False
            error = str(exc)
            pending_requests = []
        try:
            experiments = _load_experiments_safely()
        except Exception:
            experiments = [{"competition": competition, "topic": competition, "state": "unknown"}]
        snapshot["pending_request_count"] = len(pending_requests) if pending_requests else snapshot.get("pending_request_count", 0)
        result = {
            "ok": ok,
            "error": error,
            "snapshot": snapshot,
            "experiments": experiments,
            "pending_requests": pending_requests,
            "text": render_status_text(snapshot),
            "existing_insight": current_user_insight(snapshot),
        }
        with _app_state_cache_lock:
            _app_state_cache[competition] = (time.monotonic(), deepcopy(result))
        return result


def _cached_app_state(competition: str) -> dict[str, Any] | None:
    with _app_state_cache_lock:
        cached = _app_state_cache.get(competition)
        if cached is None:
            return None
        loop = (cached[1].get("snapshot") or {}).get("loop") or {}
        active = str(loop.get("status") or "").casefold() in {"starting", "running", "resuming"}
        ttl = _APP_STATE_CACHE_ACTIVE_TTL_SECONDS if active else _APP_STATE_CACHE_IDLE_TTL_SECONDS
        if time.monotonic() - cached[0] >= ttl:
            return None
        return deepcopy(cached[1])


def dacon_submission_limit_snapshot(competition: str) -> dict[str, Any]:
    profile = _load_profile_safely(competition)
    platform = str(profile.get("platform") or "").casefold()
    if platform != "dacon":
        return {"ok": True, "applicable": False}
    try:
        result = check_dacon_submission_limit(competition)
    except Exception as exc:  # noqa: BLE001 - a live network/scrape call, must not break the dashboard
        return {
            "ok": True,
            "applicable": True,
            "status": "unknown",
            "daily_submission_limit": None,
            "remaining": None,
            "next_reset_estimate": None,
            "message": f"제출 한도 조회 중 오류가 발생했습니다: {exc}",
            "auto_submit": dacon_auto_submit_allowed(competition),
        }
    return {"ok": True, "applicable": True, "auto_submit": dacon_auto_submit_allowed(competition), **result}


def render_status_text(snapshot: dict[str, Any]) -> str:
    return render_snapshot(snapshot)


# Set only by the multi-tenant AWS gateway (gateway/orchestrator.py) when it
# launches this user's task -- unset (empty) everywhere else, so the check
# below is a no-op for the local installer, dev, and Docker standalone.
# This task gets a public IP (see the NAT Gateway removal note in
# deploy/aws/README.ko.md) so the gateway can reach it directly without a
# VPC connector; the tradeoff is that the task's port is reachable by
# anyone who finds its IP, not just the gateway that proxies to it after a
# real Cognito login -- this header is what closes that gap.
_GATEWAY_SHARED_SECRET = os.environ.get("RESEARCH_AGENT_GATEWAY_SHARED_SECRET", "")


def initialize_local_auth() -> LocalAuthStore | None:
    global _local_auth_config, _local_auth_store
    if not auth_enabled():
        return None
    admin_name = os.environ.get("RESEARCH_AGENT_ADMIN_NAME", "").strip()
    admin_password = os.environ.get("RESEARCH_AGENT_ADMIN_PASSWORD", "")
    if not admin_name or not admin_password:
        raise RuntimeError(
            "로컬 인증을 사용하려면 운영자 이름과 비밀번호를 모두 설정해야 합니다: "
            "RESEARCH_AGENT_ADMIN_NAME, RESEARCH_AGENT_ADMIN_PASSWORD"
        )
    # Include the database path so test/deployment reconfiguration cannot
    # reuse a store whose temporary database has already disappeared.
    config = (admin_name, admin_password, os.environ.get("RESEARCH_AGENT_AUTH_DB", "").strip())
    with _local_auth_lock:
        if _local_auth_store is not None and _local_auth_config == config:
            return _local_auth_store
        store = LocalAuthStore()
        store.configure_admin(admin_name, admin_password)
        _local_auth_store = store
        _local_auth_config = config
        return store


class ResearchAgentHandler(BaseHTTPRequestHandler):
    server_version = "ResearchAgentHTTP/1.1"

    def handle_one_request(self) -> None:
        self._request_started_at = time.perf_counter()
        super().handle_one_request()

    def end_headers(self) -> None:
        started = getattr(self, "_request_started_at", None)
        if started is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.send_header("Server-Timing", f"app;dur={elapsed_ms:.1f}")
            if elapsed_ms >= 1000:
                self.log_message("slow_response method=%s path=%s duration_ms=%.1f", self.command, urlparse(self.path).path, elapsed_ms)
        super().end_headers()

    def _gateway_auth_ok(self) -> bool:
        if not _GATEWAY_SHARED_SECRET:
            return True
        return self.headers.get("X-Gateway-Auth") == _GATEWAY_SHARED_SECRET

    def do_GET(self) -> None:
        if not self._gateway_auth_ok():
            self.send_error(HTTPStatus.FORBIDDEN, "Direct access is not allowed")
            return
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json({"ok": True})
            return
        if auth_enabled() and parsed.path == "/login":
            self._handle_login_get(parsed)
            return
        if auth_enabled() and parsed.path in {"/account/recover", "/account/reset"}:
            reset = parsed.path == "/account/reset"
            token = self._session_token(_RESET_COOKIE) if reset else ""
            if reset and not token:
                self._redirect("/login")
                return
            if reset:
                self._send_html(_render_recovery_form(True, token=token))
            else:
                token = secrets.token_urlsafe(32)
                cookie = _session_cookie(token, name=_ANSWER_COOKIE, path="/account/recover")
                cookie["samesite"] = "Strict"
                self._send_html(_render_recovery_form(False, token=token), cookie=cookie)
            return
        if auth_enabled() and parsed.path == "/signup":
            query = parse_qs(parsed.query)
            self._send_html(render_signup_page(next_path=_safe_next_path((query.get("next") or [""])[0])))
            return
        current_user = self._require_local_user(parsed)
        if auth_enabled() and current_user is None:
            return
        if parsed.path == "/account/recovery-settings":
            if not current_user or current_user["role"] != "user":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._send_html(_render_recovery_settings(self._session_token()))
            return
        if parsed.path == "/admin/operator":
            if not _is_admin(current_user):
                self._send_html(render_access_denied_page(), status=HTTPStatus.FORBIDDEN)
                return
            query = parse_qs(parsed.query)
            view = (query.get("view") or ["runs"])[0]
            if view not in {"runs", "users", "qa"}:
                view = "runs"
            if view == "qa":
                qa_poll_replies()
            content = render_operator_content(
                view,
                message=(query.get("message") or [""])[0],
                runs=_operator_run_statuses() if view == "runs" else [],
                users=self._auth_store().list_users_with_assignments() if view == "users" else [],
                questions=qa_list_questions() if view == "qa" else [],
                reply_token=_operator_reply_token(self._session_token()) if view == "qa" else "",
                issue_token=_account_form_token(self._session_token(), "issue") if view == "users" else "",
            )
            self._send_html(_render_operator_page(current_user, content))
            return
        if parsed.path == "/examples/titanic":
            self._send_html(render_completed_example())
            return
        if parsed.path == "/examples/titanic/walkthrough":
            self._send_html(render_titanic_walkthrough())
            return
        if parsed.path == "/paper-review":
            root = review_root()
            if root is None:
                self._send_html("논문 검토가 설정되지 않았습니다.", status=HTTPStatus.NOT_FOUND)
                return
            query = parse_qs(parsed.query)
            competition = self._viewed_competition(current_user, (query.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            try:
                self._send_html(render_review_page(
                    competition, root, (query.get("request") or [""])[0],
                    desktop_knowledge=getattr(self, "desktop_knowledge", False),
                    proposal_id=(query.get("proposal") or [""])[0],
                ))
            except FileNotFoundError:
                self._send_html("논문 요청 기록을 찾을 수 없습니다.", status=HTTPStatus.NOT_FOUND)
            except ValueError:
                self._send_html("잘못된 실험 또는 요청입니다.", status=HTTPStatus.BAD_REQUEST)
            except OSError:
                self._send_html("논문 요청 기록을 읽을 수 없습니다.", status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/announcements/unread" and current_user:
            store = notice_store(project_root())
            query = parse_qs(parsed.query)
            notice_id = (query.get("id") or [""])[0]
            if notice_id:
                post = store.get(notice_id) if re.fullmatch(r"[0-9a-f]{32}", notice_id) else None
                if post is None:
                    self._send_json({}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(notice_preview(post))
            elif query.get("inbox") == ["1"]:
                self._send_json(store.inbox(int(current_user["user_id"])))
            else:
                self._send_json({"notices": store.unread(int(current_user["user_id"]))})
            return
        if parsed.path == '/announcements' or parsed.path.startswith('/announcements/'):
            self._handle_announcements_get(parsed, current_user)
            return
        if auth_enabled() and parsed.path == "/settings" and current_user.get("role") != "admin":
            self._send_html(render_access_denied_page(), status=HTTPStatus.FORBIDDEN)
            return
        if auth_enabled() and parsed.path == "/experiments":
            query = parse_qs(parsed.query)
            experiments = _load_experiments_safely()
            warmup_competitions: list[str] = []
            if current_user.get("role") == "admin":
                warmup_competitions.append(selected_competition(experiments=experiments))
            else:
                warmup_competitions.extend(
                    str(item.get("competition") or "")
                    for item in self._auth_store().assignments_for_user(int(current_user["user_id"]))
                )
            _warm_catalog_dashboard_state(experiments, priority_competitions=warmup_competitions)
            self._send_html(
                render_experiment_catalog(
                    experiments,
                    current_user,
                    self._auth_store(),
                    message=(query.get("message") or [""])[0],
                    force_tutorial=(query.get("tutorial") or [""])[0] == "1",
                    notice_token=_account_form_token(self._session_token(), "notice-read"),
                )
            )
            return
        if auth_enabled() and parsed.path == "/admin/access":
            query = parse_qs(parsed.query)
            self._send_html(
                render_access_admin(
                    _load_experiments_safely(),
                    self._auth_store().list_users_with_assignments(),
                    current_user=current_user,
                    message=(query.get("message") or [""])[0],
                )
            )
            return
        if parsed.path == "/api/status":
            query = parse_qs(parsed.query)
            competition = self._viewed_competition(current_user, (query.get("competition") or [""])[0])
            if local_execution_updates() and (query.get("execution") or [""])[0] == "1":
                payload = app_state(competition=competition, fresh=True)
                if not payload["ok"]:
                    self._send_json({"ok": False}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_json(self._execution_update(
                    payload["snapshot"], (query.get("trial_version") or [""])[0],
                ))
            else:
                self._send_json(app_state(competition=competition))
            return
        if parsed.path == "/api/dacon-submission-limit":
            query = parse_qs(parsed.query)
            competition = self._viewed_competition(current_user, (query.get("competition") or [""])[0])
            self._send_json(dacon_submission_limit_snapshot(competition))
            return
        if parsed.path == "/api/chat/history":
            query = parse_qs(parsed.query)
            session_id = clean((query.get("session_id") or [""])[0]) or None
            competition = self._viewed_competition(current_user, (query.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            try:
                self._send_json(
                    {
                        "ok": True,
                        **chat_history_snapshot(
                            competition,
                            session_id=session_id,
                        ),
                    }
                )
            except ValueError as error:
                self._send_json(
                    {"ok": False, "message": str(error)},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return
        if parsed.path == "/artifact":
            query = parse_qs(parsed.query)
            relative_path = (query.get("path") or [""])[0]
            try:
                self._send_html(render_artifact_page(relative_path))
            except FileNotFoundError:
                self.send_error(HTTPStatus.NOT_FOUND, "Artifact not found")
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid artifact path")
            return
        if parsed.path == "/api/trial-ranking":
            query = parse_qs(parsed.query)
            competition = (query.get("competition") or [""])[0]
            trial_id = (query.get("trial") or [""])[0]
            try:
                result = get_trial_ranking(competition, trial_id, refresh=True)
                self._send_json({"ok": True, "ranking": ranking_display(result)})
            except FileNotFoundError:
                self._send_json({"ok": False, "message": "회차 기록을 찾을 수 없습니다."}, status=HTTPStatus.NOT_FOUND)
            except ValueError:
                self._send_json({"ok": False, "message": "잘못된 회차입니다."}, status=HTTPStatus.BAD_REQUEST)
            except Exception:
                self._send_json({"ok": False, "message": "순위를 조회하지 못했습니다."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/experiment-control":
            query = parse_qs(parsed.query)
            competition = self._viewed_competition(current_user, (query.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            try:
                snapshot = app_state(competition=competition).get("snapshot") or {}
                self._send_json({"ok": True, "content": render_control_history(competition, snapshot)})
            except ValueError:
                self._send_json({"ok": False, "message": "잘못된 실험입니다."}, status=HTTPStatus.BAD_REQUEST)
            except Exception:
                self._send_json({"ok": False, "message": "사용량 기록을 불러오지 못했습니다."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/trial-detail":
            query = parse_qs(parsed.query)
            competition = (query.get("competition") or [""])[0]
            trial_id = (query.get("trial") or [""])[0]
            try:
                content = render_trial_detail_popup(competition, trial_id)
                self._send_json({"ok": True, "content": content})
            except FileNotFoundError:
                self._send_json({"ok": False, "message": "회차 기록을 찾을 수 없습니다."}, status=HTTPStatus.NOT_FOUND)
            except ValueError:
                self._send_json({"ok": False, "message": "잘못된 회차입니다."}, status=HTTPStatus.BAD_REQUEST)
            except Exception:
                self._send_json({"ok": False, "message": "회차 상세를 불러오지 못했습니다."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/artifact":
            query = parse_qs(parsed.query)
            relative_path = (query.get("path") or [""])[0]
            try:
                self._send_json({"ok": True, **load_artifact_content(relative_path)})
            except FileNotFoundError:
                self._send_json({"ok": False, "message": "산출물을 찾을 수 없습니다."}, status=HTTPStatus.NOT_FOUND)
            except ValueError:
                self._send_json({"ok": False, "message": "잘못된 산출물 경로입니다."}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/execution-queue":
            if _execution_queue is None or not current_user:
                self._send_json({}, status=HTTPStatus.NOT_FOUND)
                return
            competition = clean((parse_qs(parsed.query).get("competition") or [""])[0])
            self._send_json({
                **_execution_queue.status(competition, int(current_user["user_id"]), admin=_is_admin(current_user)),
                "csrf": _account_form_token(self._session_token(), "queue-cancel"),
            })
            return
        if parsed.path == "/api/qa/list":
            poll_result = qa_poll_replies()
            questions = qa_list_questions()
            is_admin = bool(current_user.get("role") == "admin")
            if auth_enabled() and not is_admin:
                questions = [
                    item for item in questions
                    if str(item.get("user_id") or "") == str(current_user["user_id"])
                ]
                questions = [
                    {
                        key: item.get(key)
                        for key in ("question_id", "question", "sent_at", "answer", "answered_at")
                    }
                    for item in questions
                ]
            if auth_enabled():
                self._auth_store().mark_qa_answers_read(int(current_user["user_id"]), questions)
            self._send_json(
                {
                    "ok": poll_result.get("ok", True),
                    "message": poll_result.get("message", ""),
                    "questions": questions,
                }
            )
            return
        if parsed.path == "/api/qa/unread":
            poll_result = qa_poll_replies()
            questions = qa_list_questions()
            if auth_enabled() and current_user.get("role") != "admin":
                questions = [
                    item for item in questions
                    if str(item.get("user_id") or "") == str(current_user["user_id"])
                ]
            unread_count = self._auth_store().qa_unread_count(int(current_user["user_id"]), questions) if auth_enabled() else 0
            self._send_json({
                "ok": poll_result.get("ok", True),
                "message": poll_result.get("message", ""),
                "unread_count": unread_count,
            })
            return
        if parsed.path == "/api/tutorial/status":
            tutorial_id = clean((parse_qs(parsed.query).get("tutorial_id") or [""])[0])
            self._send_json(
                {
                    "ok": True,
                    "completed": bool(
                        tutorial_id
                        and self._auth_store().has_completed_tutorial(int(current_user["user_id"]), tutorial_id)
                    ),
                }
            )
            return
        if parsed.path == "/settings":
            query = parse_qs(parsed.query)
            self._send_html(
                render_settings(
                    credentials_status(),
                    saved=(query.get("saved") or [""])[0] == "1",
                    first_run=needs_onboarding(),
                )
            )
            return
        if parsed.path == "/":
            if needs_onboarding() and not auth_enabled():
                self._redirect("/settings")
                return
            query = parse_qs(parsed.query)
            requested_competition = clean((query.get("competition") or [""])[0])
            if auth_enabled() and current_user.get("role") != "admin":
                assignments = self._auth_store().assignments_for_user(int(current_user["user_id"]))
                if not requested_competition:
                    message = (
                        "아직 사용 중인 실험이 없습니다. 실험 목록에서 사용할 실험을 추가해 주세요."
                        if not assignments
                        else "왼쪽 내 실험 메뉴에서 열 실험을 선택해 주세요."
                    )
                    self._redirect(
                        "/experiments?"
                        + urlencode({"message": message})
                    )
                    return
            competition = self._viewed_competition(current_user, requested_competition)
            can_edit = self._can_edit_experiment(current_user, competition)
            # In AWS, worker tasks persist the current trial state and update
            # the state DB themselves.  Rebuilding the DB from every EFS
            # artifact on a page refresh makes navigation take tens of seconds.
            # Keep a forced filesystem sync as a local-only maintenance tool.
            force_sync = (
                (query.get("sync") or [""])[0] == "1"
                and not aws_deployment_mode()
            )
            self._send_html(
                render_home(
                    app_state(sync=force_sync, competition=competition,
                              fresh=(query.get("refresh_execution") or [""])[0] == "1" and not aws_deployment_mode()),
                    message=(query.get("message") or [""])[0],
                    answer=(query.get("answer") or [""])[0],
                    start_error=(query.get("start_error") or [""])[0],
                    current_user=current_user,
                    can_edit=can_edit,
                    assignment=(
                        ", ".join(item["competition"] for item in self._auth_store().assignments_for_user(int(current_user["user_id"])))
                        if auth_enabled() and current_user.get("role") != "admin"
                        else None
                    ),
                    force_dashboard_tutorial=(query.get("tutorial") or [""])[0] == "1",
                )
            )
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        if not self._gateway_auth_ok():
            self.send_error(HTTPStatus.FORBIDDEN, "Direct access is not allowed")
            return
        parsed = urlparse(self.path)
        if auth_enabled() and parsed.path == "/signup":
            self._handle_signup_post()
            return
        if auth_enabled() and parsed.path == "/login":
            self._handle_login_post()
            return
        if auth_enabled() and parsed.path in {"/account/recover", "/account/reset"}:
            self._handle_password_recovery(parsed.path == "/account/reset")
            return
        if auth_enabled() and parsed.path == "/logout":
            self._handle_logout_post()
            return
        current_user = self._require_local_user(parsed)
        if auth_enabled() and current_user is None:
            return
        if parsed.path == "/account/recovery-settings":
            if not current_user or current_user["role"] != "user":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._handle_recovery_settings(int(current_user["user_id"]))
            return
        if parsed.path == "/admin/operator/temporary-password":
            if not _is_admin(current_user):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._handle_temporary_password()
            return
        if parsed.path == "/api/announcements/read" and current_user:
            data = self._form_data()
            if not _account_form_verified(data, self._session_token(), "notice-read"):
                self._send_json({}, status=HTTPStatus.FORBIDDEN)
                return
            notice_id = (data.get("id") or [""])[0]
            if not re.fullmatch(r"[0-9a-f]{32}", notice_id):
                self._send_json({}, status=HTTPStatus.BAD_REQUEST)
                return
            user_id = int(current_user["user_id"])
            store = notice_store(project_root())
            store.mark_read(user_id, notice_id)
            self._send_json({"count": len(store.unread(user_id))})
            return
        if parsed.path in {'/api/announcements/save', '/api/announcements/delete', '/api/announcements/images'}:
            self._handle_announcements_post(parsed, current_user)
            return
        if auth_enabled() and parsed.path in {"/settings", "/admin/assignment"} and current_user.get("role") != "admin":
            self._send_html(render_access_denied_page(), status=HTTPStatus.FORBIDDEN)
            return
        if auth_enabled() and parsed.path == "/assign-experiment":
            data = self._form_data()
            competition = clean((data.get("competition") or [""])[0])
            if current_user.get("role") == "admin":
                self._redirect("/experiments?" + urlencode({"message": "운영자는 실험 배정이 필요하지 않습니다."}))
                return
            if competition not in _registered_competition_ids():
                self._send_html(render_access_denied_page("등록되지 않은 실험입니다."), status=HTTPStatus.BAD_REQUEST)
                return
            try:
                self._auth_store().assign_experiment(int(current_user["user_id"]), competition)
            except AuthError as error:
                self._redirect("/experiments?" + urlencode({"message": str(error)}))
                return
            self._redirect("/experiments?" + urlencode({"message": "내 실험에 추가했습니다. 왼쪽 내 실험 메뉴에서 열 수 있습니다."}))
            return
        if auth_enabled() and parsed.path == "/unassign-experiment":
            data = self._form_data()
            competition = clean((data.get("competition") or [""])[0])
            if current_user.get("role") == "admin":
                self._redirect("/experiments?" + urlencode({"message": "운영자 계정은 실험 사용 해제가 필요하지 않습니다."}))
                return
            try:
                removed = self._auth_store().unassign_experiment(int(current_user["user_id"]), competition)
                message = "사용 중인 실험에서 해제했습니다." if removed else "이미 사용 해제된 실험입니다."
            except AuthError as error:
                message = str(error)
            self._redirect("/experiments?" + urlencode({"message": message}))
            return
        if auth_enabled() and parsed.path == "/admin/assignment":
            data = self._form_data()
            raw_user_id = clean((data.get("user_id") or [""])[0])
            competition = clean((data.get("competition") or [""])[0])
            try:
                user_id = int(raw_user_id)
                if competition:
                    if competition not in _registered_competition_ids():
                        raise AuthError("등록되지 않은 실험입니다.")
                    self._auth_store().assign_experiment(user_id, competition, force=True)
                    message = "실험 배정을 저장했습니다."
                else:
                    self._auth_store().unassign_user(user_id)
                    message = "실험 배정을 해제했습니다."
            except (ValueError, AuthError) as error:
                message = str(error) or "사용자를 확인해주세요."
            self._redirect("/admin/access?" + urlencode({"message": message}))
            return
        if auth_enabled() and parsed.path == "/manage/delete-experiment":
            data = self._form_data()
            competition = clean((data.get("competition") or [""])[0])
            if not competition or not self._can_edit_experiment(current_user, competition):
                self._redirect("/admin/access?" + urlencode({"message": "본인이 사용 중인 실험만 삭제할 수 있습니다."}))
                return
            if current_user.get("role") != "admin":
                members = self._auth_store().assignments_for_experiment(competition)
                if any(int(member["user_id"]) != int(current_user["user_id"]) for member in members):
                    self._redirect(
                        "/admin/access?"
                        + urlencode({"message": "다른 사용자가 함께 사용하는 실험은 운영자만 삭제할 수 있습니다."})
                    )
                    return
            message = delete_experiment_from_form(data)
            if "실험을 삭제했습니다." in message:
                self._auth_store().unassign_experiment_from_all(competition)
            self._redirect("/admin/access?" + urlencode({"message": message}))
            return
        if auth_enabled() and parsed.path == "/manage/experiment":
            data = self._form_data()
            if clean((data.get("action") or [""])[0]) == "new_experiment_analyze":
                settings, message = analyze_new_experiment_from_form(data)
                self._send_html(
                    render_experiment_catalog(
                        _load_experiments_safely(),
                        current_user,
                        self._auth_store(),
                        message=message,
                        new_experiment_settings=settings,
                        notice_token=_account_form_token(self._session_token(), "notice-read"),
                    )
                )
                return
            self._redirect("/experiments?" + urlencode({"message": "알 수 없는 실험 등록 요청입니다."}))
            return
        if parsed.path == "/admin/operator/reply":
            if not _is_admin(current_user):
                self._send_html(render_access_denied_page(), status=HTTPStatus.FORBIDDEN)
                return
            data = self._form_data()
            token = (data.get("reply_token") or [""])[0]
            if not token.isascii() or not secrets.compare_digest(token, _operator_reply_token(self._session_token())):
                self._send_html(render_access_denied_page("답변 화면을 새로 열어주세요."), status=HTTPStatus.FORBIDDEN)
                return
            try:
                message = qa_answer_question(
                    (data.get("question_id") or [""])[0],
                    (data.get("answer") or [""])[0],
                )
            except OSError:
                message = "답변을 저장하지 못했습니다. 다시 시도해주세요."
            self._redirect("/admin/operator?" + urlencode({"view": "qa", "message": message}))
            return
        if parsed.path == "/api/execution-queue/cancel":
            if _execution_queue is None or not current_user:
                self._send_json({}, status=HTTPStatus.NOT_FOUND)
                return
            data = self._form_data()
            if not _account_form_verified(data, self._session_token(), "queue-cancel"):
                self._send_json({"ok": False}, status=HTTPStatus.FORBIDDEN)
                return
            row_id = (data.get("id") or [""])[0]
            cancelled = row_id.isascii() and row_id.isdecimal() and len(row_id) < 19 and _execution_queue.cancel(
                int(row_id), int(current_user["user_id"]), admin=_is_admin(current_user),
            )
            self._send_json({"ok": cancelled}, status=HTTPStatus.OK if cancelled else HTTPStatus.CONFLICT)
            return
        if parsed.path == "/api/qa/send":
            data = self._form_data()
            question = clean((data.get("qa_question") or [""])[0])
            result = qa_send_question(
                question,
                user_id=int(current_user["user_id"]) if auth_enabled() else None,
                user_name=str(current_user["name"]) if auth_enabled() else "",
            )
            self._send_json(result, status=HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/tutorial/complete":
            data = self._form_data()
            tutorial_id = clean((data.get("tutorial_id") or [""])[0])
            if tutorial_id not in {EXPERIMENT_CATALOG_TUTORIAL_ID, EXPERIMENT_DASHBOARD_TUTORIAL_ID}:
                self._send_json({"ok": False, "message": "알 수 없는 안내입니다."}, status=HTTPStatus.BAD_REQUEST)
                return
            self._auth_store().complete_tutorial(int(current_user["user_id"]), tutorial_id)
            self._send_json({"ok": True, "completed": True})
            return
        if parsed.path == "/settings":
            data = self._form_data()
            # save_credentials always (re)writes credentials.json, even with
            # nothing new to merge -- this is also what marks first-run
            # onboarding as done for the "/" redirect above, "skip" included.
            save_credentials({name: (data.get(name) or [""])[0] for name, _, _, _ in CREDENTIAL_FIELDS})
            set_credentials_environ(
                {name: clean((data.get(name) or [""])[0]) for name, _, _, _ in CREDENTIAL_FIELDS},
                overwrite=True,
            )
            self._redirect("/settings?saved=1")
            return
        if parsed.path == "/action":
            self._handle_action(current_user)
            return
        if parsed.path == "/api/dacon-submission-limit":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            raw_value = clean((data.get("value") or [""])[0])
            try:
                value = int(raw_value)
                if value <= 0:
                    raise ValueError
            except ValueError:
                self._send_json(
                    {"ok": False, "message": "1 이상의 정수를 입력해주세요."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            set_dacon_submission_limit_override(competition, value)
            self._send_json(dacon_submission_limit_snapshot(competition))
            return
        if parsed.path == "/api/submit-trial":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            trial_id = clean((data.get("trial_id") or [""])[0])
            if not trial_id:
                self._send_json({"ok": False, "message": "trial_id가 필요합니다."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                result = submit_trial_manually(competition, trial_id)
            except Exception as error:
                self._send_json(
                    {"ok": False, "message": f"제출 중 오류가 발생했습니다: {error}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return
            # submit_trial_manually writes submission_run.json (and the lb_score
            # it just read back from DACON) straight to disk; nothing else in
            # this request pulls that into the state DB the dashboard reads
            # from. Without this, the score sat correctly on disk but stayed
            # invisible until someone happened to click the manual refresh
            # link (real incident this fixes).
            try:
                sync_state_db(competition)
            except Exception:
                pass  # a submission that already succeeded must not be reported as failed over a display refresh
            self._send_json(result, status=HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/dacon-auto-submit":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            enabled = (data.get("enabled") or [""])[0] in {"1", "true", "on"}
            set_dacon_auto_submit(competition, enabled)
            self._send_json(dacon_submission_limit_snapshot(competition))
            return
        if parsed.path == "/api/insight":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            result = record_insight(
                (data.get("insight") or [""])[0],
                competition=competition,
                author=current_user,
            )
            self._send_json(result, status=HTTPStatus.OK if result["ok"] else HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/question":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            question = clean((data.get("question") or [""])[0])
            if not question:
                self._send_json({"ok": False, "message": "질문을 입력해주세요."}, status=HTTPStatus.BAD_REQUEST)
                return
            session_id = clean((data.get("session_id") or [""])[0]) or None
            try:
                result = ask_agent_exchange(question, session_id=session_id, competition=competition)
            except Exception as error:
                self._send_json(
                    {"ok": False, "message": f"답변 또는 대화 기록 저장에 실패했습니다: {error}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return
            self._send_json(
                {
                    "ok": True,
                    "question": question,
                    "answer": result["rendered_answer"],
                    "history": result["history"],
                }
            )
            return
        if parsed.path == "/api/chat/session":
            data = self._form_data()
            competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
            if not self._require_experiment_editor(current_user, competition):
                return
            try:
                self._send_json({"ok": True, **start_new_chat(competition)})
            except Exception as error:
                self._send_json(
                    {"ok": False, "message": f"새 대화를 만들지 못했습니다: {error}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return
        if parsed.path == "/api/upload-data":
            query = parse_qs(parsed.query)
            competition = clean((query.get("competition") or [""])[0]) or selected_competition()
            if not self._can_edit_experiment(current_user, competition):
                self._send_json({"ok": False, "message": "본인이 사용 중인 실험에만 데이터를 등록할 수 있습니다."}, status=HTTPStatus.FORBIDDEN)
                return
            self._handle_upload_data(competition)
            return
        if parsed.path == "/api/register-experiment":
            data = self._form_data()
            message, competition = register_experiment_for_user(data, current_user)
            self._send_json({"ok": competition is not None, "message": message, "competition": competition})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _auth_store(self) -> LocalAuthStore:
        store = initialize_local_auth()
        if store is None:
            raise RuntimeError("로컬 인증이 비활성화되어 있습니다.")
        return store

    def _session_token(self, cookie_name: str = AUTH_COOKIE) -> str:
        raw = self.headers.get("Cookie", "")
        if not raw:
            return ""
        try:
            jar = http.cookies.SimpleCookie()
            jar.load(raw)
        except http.cookies.CookieError:
            return ""
        morsel = jar.get(cookie_name)
        return morsel.value if morsel is not None else ""

    def _handle_announcements_get(self, parsed, user) -> None:
        store = notice_store(project_root())
        admin = bool(user and user.get('role') == 'admin')
        if parsed.path.startswith('/announcements/images/'):
            image = store.image(parsed.path.removeprefix('/announcements/images/'), admin=admin)
            if not image:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            path, mime = image
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'private, no-store')
            self.end_headers()
            self.wfile.write(data)
            return
        match = re.fullmatch(r'/announcements/([0-9a-f]{32})(/edit)?', parsed.path)
        editor = parsed.path == '/announcements/new' or bool(match and match[2])
        if editor and not admin:
            self._send_html(render_access_denied_page(), status=HTTPStatus.FORBIDDEN)
            return
        post = store.get(match[1], admin=admin) if match else None
        if match and not post:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not match and parsed.path not in {'/announcements', '/announcements/new'}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if post and not editor and user and post["status"] == "published":
            store.mark_read(int(user["user_id"]), post["id"])
        query = (parse_qs(parsed.query).get('q') or [''])[0][:150]
        self._send_html(render_announcements_page(store.list(admin=admin, query=query), user, post=post, editor=editor, query=query))

    def _handle_announcements_post(self, parsed, user) -> None:
        if not user or user.get('role') != 'admin':
            self._send_json({'ok': False, 'message': '운영자만 공지를 작성할 수 있습니다.'}, status=HTTPStatus.FORBIDDEN)
            return
        if self.headers.get('X-Notice-Request') != '1':
            self._send_json({'ok': False, 'message': '올바르지 않은 요청입니다.'}, status=HTTPStatus.FORBIDDEN)
            return
        upload = parsed.path.endswith('/images')
        maximum = MAX_IMAGE_BYTES if upload else MAX_BODY_BYTES + 10_000
        try:
            length = int(self.headers.get('Content-Length') or '0')
        except ValueError:
            length = 0
        if not 0 < length <= maximum:
            self.close_connection = True
            self._send_json({'ok': False, 'message': '첨부 사진은 8MB, 본문은 500KB 이하로 입력해주세요.'}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        if not upload and self.headers.get('Content-Type','').split(';')[0] != 'application/json':
            self.close_connection = True
            self._send_json({'ok': False, 'message': '올바르지 않은 요청 형식입니다.'}, status=HTTPStatus.BAD_REQUEST)
            return
        try:
            body = self.rfile.read(length)
            store = notice_store(project_root())
            if upload:
                result = store.upload(body)
            else:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise NoticeError('올바르지 않은 공지 내용입니다.')
                if parsed.path.endswith('/delete'):
                    store.delete(data.get('id'), data.get('revision'))
                    result = {}
                else:
                    result = {'post': store.save(data, author=str(user['name']))}
        except (NoticeError, json.JSONDecodeError, UnicodeDecodeError) as error:
            self._send_json({'ok': False, 'message': str(error) if isinstance(error, NoticeError) else '공지 내용을 읽을 수 없습니다.'}, status=HTTPStatus.BAD_REQUEST)
            return
        self._send_json({'ok': True, **result})

    def _require_local_user(self, parsed) -> dict[str, Any] | None:
        if not auth_enabled():
            return None
        user = self._auth_store().user_for_session(self._session_token())
        if user is not None:
            return user
        if parsed.path.startswith("/api/"):
            self._send_json(
                {"ok": False, "message": "로그인이 필요합니다."},
                status=HTTPStatus.UNAUTHORIZED,
            )
        else:
            next_path = parsed.path or "/"
            if parsed.query:
                next_path = f"{next_path}?{parsed.query}"
            self._redirect(f"/login?{urlencode({'next': next_path})}")
        return None

    def _viewed_competition(self, user: dict[str, Any] | None, requested: str = "") -> str:
        requested = clean(requested)
        if requested:
            return requested
        if auth_enabled() and user and user.get("role") != "admin":
            assignments = self._auth_store().assignments_for_user(int(user["user_id"]))
            if assignments:
                return str(assignments[0]["competition"])
        return selected_competition()

    def _can_edit_experiment(self, user: dict[str, Any] | None, competition: str) -> bool:
        if not auth_enabled():
            return True
        if not user:
            return False
        if user.get("role") == "admin":
            return True
        return any(
            item["competition"] == competition
            for item in self._auth_store().assignments_for_user(int(user["user_id"]))
        )

    def _require_experiment_editor(self, user: dict[str, Any] | None, competition: str) -> bool:
        if self._can_edit_experiment(user, competition):
            return True
        message = "다른 사용자의 실험은 결과와 산출물만 확인할 수 있습니다."
        if self.path.startswith("/api/"):
            self._send_json({"ok": False, "message": message}, status=HTTPStatus.FORBIDDEN)
        else:
            self._redirect("/experiments?" + urlencode({"message": message}))
        return False

    def _handle_login_get(self, parsed) -> None:
        query = parse_qs(parsed.query)
        next_path = _safe_next_path((query.get("next") or [""])[0])
        if self._auth_store().user_for_session(self._session_token()) is not None:
            self._redirect(next_path)
            return
        self._send_html(
            render_login_page(
                created=(query.get("created") or [""])[0] == "1",
                next_path=next_path,
            )
        )

    def _handle_signup_post(self) -> None:
        data = self._form_data()
        name = clean((data.get("name") or [""])[0])
        password = (data.get("password") or [""])[0]
        confirmation = (data.get("password_confirm") or [""])[0]
        next_path = _safe_next_path((data.get("next") or [""])[0])
        if password != confirmation:
            self._send_html(
                render_signup_page(name=name, error="비밀번호가 일치하지 않습니다.", next_path=next_path),
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        try:
            self._auth_store().create_user(name, password)
        except AuthError as error:
            self._send_html(
                render_signup_page(name=name, error=str(error), next_path=next_path),
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        params = {"created": "1"}
        if next_path != "/experiments":
            params["next"] = next_path
        self._redirect("/login?" + urlencode(params))

    def _handle_login_post(self) -> None:
        data = self._form_data()
        name = clean((data.get("name") or [""])[0])
        password = (data.get("password") or [""])[0]
        next_path = _safe_next_path((data.get("next") or [""])[0])
        store = self._auth_store()
        token = store.login_session(name, password)
        if token is None:
            temporary_token = store.begin_temporary_reset(name, password)
            if temporary_token:
                self._account_redirect("/account/reset", _recovery_cookie(temporary_token))
                return
            self._send_html(
                render_login_page(
                    name=name,
                    error="이름 또는 비밀번호가 올바르지 않습니다.",
                    next_path=next_path,
                ),
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        self._account_redirect(next_path, _session_cookie(token))

    def _account_redirect(self, location: str, *cookies: http.cookies.Morsel) -> None:
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        for cookie in cookies:
            self.send_header("Set-Cookie", cookie.OutputString())
        self.end_headers()

    def _handle_temporary_password(self) -> None:
        data = self._form_data()
        if not _account_form_verified(data, self._session_token(), "issue"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            user_id = int((data.get("user_id") or [""])[0])
            if not 1 <= user_id < 2**63:
                raise ValueError
            name, password = self._auth_store().issue_temporary_password(user_id)
        except ValueError:
            self._redirect("/admin/operator?" + urlencode({
                "view": "users", "message": "임시 비밀번호를 발급할 유저를 찾을 수 없습니다.",
            }))
            return
        self._send_html(_auth_page(
            title="임시 비밀번호 발급",
            heading=f"{name} 계정 임시 비밀번호",
            description="발급 후 24시간 동안 사용할 수 있어요. 이 화면에서만 확인할 수 있으니 유저에게 직접 전달하세요.",
            form=f'<p><code>{escape(password)}</code></p><p><a href="/admin/operator?view=users">유저 목록으로</a></p>',
        ))

    def _handle_recovery_settings(self, user_id: int) -> None:
        data = self._form_data()
        token = self._session_token()
        if not _account_form_verified(data, token, "settings"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            self._auth_store().set_recovery_answer(
                user_id, (data.get("current_password") or [""])[0], (data.get("answer") or [""])[0],
            )
        except AuthError as error:
            self._send_html(_render_recovery_settings(token, error=str(error)), status=HTTPStatus.BAD_REQUEST)
            return
        self._send_html(_render_recovery_settings(token, saved=True))

    def _handle_password_recovery(self, temporary: bool) -> None:
        data = self._form_data()
        token = self._session_token(_RESET_COOKIE if temporary else _ANSWER_COOKIE)
        if not _account_form_verified(data, token, "reset" if temporary else "answer"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        password = (data.get("password") or [""])[0]
        name = (data.get("name") or [""])[0][:32]
        store = self._auth_store()
        try:
            if password != (data.get("password_confirm") or [""])[0]:
                raise AuthError("비밀번호가 일치하지 않습니다.")
            if temporary:
                session = store.finish_temporary_reset(token, password)
                if not session:
                    raise AuthError("재설정 시간이 지났거나 이미 사용했어요. 로그인 화면에서 다시 시작해주세요.")
            else:
                session = store.reset_with_answer(name, (data.get("answer") or [""])[0], password)
                if not session:
                    raise AuthError("이름이나 답변을 확인해주세요. 여러 번 실패했다면 15분 뒤 다시 시도해주세요.")
        except AuthError as error:
            self._send_html(
                _render_recovery_form(temporary, token=token, error=str(error), name=name),
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        self._account_redirect("/experiments", _session_cookie(session), _recovery_cookie(""))

    def _handle_logout_post(self) -> None:
        self._auth_store().revoke_session(self._session_token())
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/login")
        self.send_header("Set-Cookie", _expired_session_cookie().OutputString())
        self.end_headers()

    def _handle_upload_data(self, competition: str) -> None:
        if not competition:
            self._send_json({"ok": False, "message": "선택된 실험이 없습니다."}, status=HTTPStatus.BAD_REQUEST)
            return
        target_dir = workspace_data_dir(competition)
        if target_dir is None:
            self._send_json(
                {"ok": False, "message": "이 실험은 아직 워크스페이스 경로가 없습니다. 실험을 다시 등록해주세요."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length)
        files = parse_multipart_files(self.headers.get("Content-Type") or "", body)
        if not files:
            self._send_json({"ok": False, "message": "업로드할 파일이 없습니다."}, status=HTTPStatus.BAD_REQUEST)
            return
        result = save_uploaded_files(files, target_dir)
        if result.get("ok") and result.get("saved"):
            refresh_workspace_inventory(competition, target_dir.parent)
            result["detected_schema"] = _infer_schema_from_data(str(target_dir))
        self._send_json(result)

    def log_message(self, format: str, *args: Any) -> None:
        print("%s - - [%s] %s" % (self.address_string(), self.log_date_time_string(), format % args), flush=True)

    def _handle_action(self, current_user: dict[str, Any] | None = None) -> None:
        data = self._form_data()
        action = (data.get("action") or [""])[0]
        competition = self._viewed_competition(current_user, (data.get("competition") or [""])[0])
        message = ""
        answer = ""
        start_error = ""
        try:
            if action == "select":
                if competition and not auth_enabled():
                    select_competition(competition)
                message = f"{competition} 실험을 열었습니다."
            elif action == "start":
                if not self._require_experiment_editor(current_user, competition):
                    return
                readiness = validate_aws_path_readiness(competition) if aws_deployment_mode() else None
                if readiness and readiness["status"] != "ready":
                    message = "AWS 실행을 시작할 수 없습니다. EFS 경로 점검이 필요합니다: " + ", ".join(readiness["issues"])
                elif aws_deployment_mode():
                    requested_count, count_error = requested_trial_count(data)
                    if count_error:
                        message = count_error
                    elif requested_count > MAX_ECS_TRIALS_PER_REQUEST:
                        message = f"AWS 실행은 한 번에 최대 {MAX_ECS_TRIALS_PER_REQUEST}회까지만 요청할 수 있습니다."
                    elif _execution_queue is not None and current_user:
                        snapshot = experiment_snapshot(competition, sync=False)
                        message = _execution_queue.enqueue(
                            current_user, competition, str(snapshot.get("next_trial") or "trial_001"),
                            requested_count, clean((data.get("start_request_id") or [""])[0]),
                        )
                    elif auth_enabled() and current_user and current_user.get("role") == "user":
                        store = self._auth_store()
                        quota_before_start = store.execution_quota_snapshot(int(current_user["user_id"]))
                        if requested_count > quota_before_start["remaining"]:
                            message = execution_quota_message(quota_before_start, requested_count)
                            start_error = message
                        else:
                            message = start_aws_experiment(
                                competition,
                                current_user,
                                requested_count,
                                request_id=clean((data.get("start_request_id") or [""])[0]),
                            )
                            if message.startswith("AWS 실험 작업을 시작했습니다."):
                                quota = store.consume_execution_quota(int(current_user["user_id"]), requested_count)
                                message += f"\n- 오늘 실행: {quota['used']} / {quota['limit']}회 (남은 {quota['remaining']}회)"
                    else:
                        message = start_aws_experiment(
                            competition,
                            current_user,
                            requested_count,
                            request_id=clean((data.get("start_request_id") or [""])[0]),
                        )
                elif auth_enabled() and current_user and current_user.get("role") == "user":
                    if (data.get("continuous") or [""])[0] == "1":
                        message = "일일 실행 한도에서는 연속 실행을 사용할 수 없습니다. 실행 횟수를 지정해주세요."
                    else:
                        requested_count, count_error = requested_trial_count(data)
                        if count_error:
                            message = count_error
                        else:
                            store = self._auth_store()
                            quota_before_start = store.execution_quota_snapshot(int(current_user["user_id"]))
                            if requested_count > quota_before_start["remaining"]:
                                message = execution_quota_message(quota_before_start, requested_count)
                                start_error = message
                            elif pilot_test_mode():
                                quota = store.consume_execution_quota(int(current_user["user_id"]), requested_count)
                                message = (
                                    f"파일럿 모의 실행 {requested_count}회를 기록했습니다. "
                                    f"오늘 {quota['used']} / {quota['limit']}회, 남은 횟수 {quota['remaining']}회입니다."
                                )
                            else:
                                message = start_from_form(data, competition=competition)
                                if message.startswith("자동 실험을 시작했습니다."):
                                    quota = store.consume_execution_quota(int(current_user["user_id"]), requested_count)
                                    if quota["allowed"]:
                                        message += f"\n- 오늘 실행: {quota['used']} / {quota['limit']}회 (남은 {quota['remaining']}회)"
                                    else:
                                        message += "\n- 실행 한도 기록을 갱신하지 못했습니다. 운영자에게 알려주세요."
                else:
                    message = start_from_form(data, competition=competition)
            elif action == "stop":
                if not self._require_experiment_editor(current_user, competition):
                    return
                message = request_experiment_stop(competition)
            elif action == "refresh":
                message = "상태를 다시 불러왔습니다."
            elif action == "question":
                if not self._require_experiment_editor(current_user, competition):
                    return
                question = clean((data.get("question") or [""])[0])
                answer = ask_agent(question, competition=competition)
                message = "에이전트 답변을 생성했습니다." if answer else "질문을 입력해주세요."
            elif action == "insight":
                if not self._require_experiment_editor(current_user, competition):
                    return
                result = record_insight(
                    (data.get("insight") or [""])[0],
                    competition=competition,
                    author=current_user,
                )
                message = result["message"]
            elif action == "feedback":
                if not self._require_experiment_editor(current_user, competition):
                    return
                message = record_feedback_response(data)
            elif action == "new_experiment_analyze":
                settings, message = analyze_new_experiment_from_form(data)
                self._send_html(
                    render_home(
                        app_state(competition=competition),
                        message=message,
                        new_experiment_settings=settings,
                        current_user=current_user,
                        can_edit=True,
                    )
                )
                return
            elif action == "new_experiment":
                message, _ = register_experiment_for_user(data, current_user)
            elif action == "delete_experiment":
                if not self._can_edit_experiment(current_user, competition):
                    self._send_html(render_access_denied_page("본인이 사용 중인 실험만 삭제할 수 있습니다."), status=HTTPStatus.FORBIDDEN)
                    return
                message = delete_experiment_from_form(data)
                if auth_enabled() and "실험을 삭제했습니다." in message:
                    self._auth_store().unassign_experiment_from_all(competition)
            else:
                message = "알 수 없는 요청입니다."
        except Exception as exc:
            message = f"요청 처리 중 오류가 발생했습니다: {exc}"
        refresh_execution = action in {"start", "stop", "refresh"} and not aws_deployment_mode()
        if refresh_execution:
            with _app_state_cache_lock:
                _app_state_cache.pop(competition, None)
            with _trial_table_cache_lock:
                _trial_table_cache.pop(competition, None)
        if action in {"start", "stop"} and local_execution_updates() and self.headers.get("Accept") == "application/json":
            self._send_json({"ok": True, "message": message})
            return
        self._redirect_home(
            message=message,
            answer=answer,
            competition=competition,
            start_error=start_error,
            refresh_execution=refresh_execution,
        )

    def _form_data(self) -> dict[str, list[str]]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return parse_qs(raw, keep_blank_values=True)

    def _execution_update(self, snapshot: dict[str, Any], trial_version: str) -> dict[str, Any]:
        return local_execution_update(snapshot, trial_version)

    def _redirect_home(
        self,
        *,
        message: str = "",
        answer: str = "",
        competition: str = "",
        start_error: str = "",
        refresh_execution: bool = False,
    ) -> None:
        query = urlencode(
            {
                "message": message,
                "answer": answer,
                "competition": competition,
                **({"start_error": start_error} if start_error else {}),
                **({"refresh_execution": "1"} if refresh_execution else {}),
            }
        )
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/?{query}")
        self.end_headers()

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", location)
        self.end_headers()

    def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(
        self, body: str, *, status: HTTPStatus = HTTPStatus.OK, cookie: http.cookies.Morsel | None = None,
    ) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(encoded)))
        if cookie is not None:
            self.send_header("Set-Cookie", cookie.OutputString())
        self.end_headers()
        self.wfile.write(encoded)


def start_from_form(data: dict[str, list[str]], *, competition: str | None = None) -> str:
    competition = competition or selected_competition()
    continuous = (data.get("continuous") or [""])[0] == "1"
    if continuous:
        return start_experiment(competition, continuous=True)
    raw_count = clean((data.get("trial_count") or ["1"])[0]) or "1"
    try:
        trial_count = int(raw_count)
    except ValueError:
        return "실험 횟수는 숫자로 입력해주세요."
    if trial_count < 1:
        return "실험 횟수는 1 이상이어야 합니다."
    return start_experiment(competition, trial_count=trial_count)


def start_aws_experiment(
    competition: str,
    current_user: dict[str, Any] | None,
    trial_count: int,
    *,
    request_id: str = "",
) -> str:
    """Queue the registered experiment in ECS instead of running it in the web task."""
    if not current_user or current_user.get("user_id") is None:
        return "AWS 실험 실행에는 로그인한 사용자 정보가 필요합니다."
    store = initialize_local_auth() if auth_enabled() else None
    if store is not None and request_id:
        try:
            started = store.begin_execution_start(int(current_user["user_id"]), competition, request_id)
        except AuthError as error:
            return str(error)
        if not started["created"]:
            if started["status"] == "starting":
                return "동일한 실행 요청을 이미 처리 중입니다. 잠시 후 상태를 확인해주세요."
            return "동일한 실행 요청은 이미 처리되었습니다. 새로고침 후 상태를 확인해주세요."
    try:
        snapshot = app_state(competition=competition).get("snapshot") or {}
        trial_id = str(snapshot.get("next_trial") or "trial_001")
        _mark_aws_execution_state(
            competition,
            trial_id=trial_id,
            status="starting",
            phase="waiting_for_ecs",
            error=None,
        )
        task = launch_ecs_experiment(
            competition,
            user_id=int(current_user["user_id"]),
            trial_id=trial_id,
            trial_count=trial_count,
        )
    except (EcsExecutionError, ValueError) as error:
        message = f"AWS 실험 작업을 시작하지 못했습니다: {error}"
        _mark_aws_execution_state(
            competition,
            trial_id=locals().get("trial_id", "trial_001"),
            status="failed",
            phase="launching",
            error=message,
        )
        if store is not None and request_id:
            store.complete_execution_start(request_id, status="failed", message=message)
        return message
    message = "\n".join(
        [
            "AWS 실험 작업을 시작했습니다.",
            f"- 실험: {competition}",
            f"- 시작 trial: {trial_id}",
            f"- 요청 횟수: {trial_count}회",
            f"- ECS 작업 ID: {task['task_id']}",
        ]
    )
    _mark_aws_execution_state(
        competition,
        trial_id=trial_id,
        status="starting",
        phase="waiting_for_worker",
        error=None,
        ecs_task_id=task["task_id"],
    )
    if store is not None and request_id:
        store.complete_execution_start(request_id, status="launched", message=message)
    return message


def _mark_aws_execution_state(
    competition: str,
    *,
    trial_id: str,
    status: str,
    phase: str,
    error: str | None,
    ecs_task_id: str | None = None,
) -> None:
    """Persist launch progress before the asynchronous worker writes its state."""
    path = competition_loop_state_path(competition)
    try:
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        current = {}
    state = {
        **current,
        "competition": competition,
        "status": status,
        "phase": phase,
        "current_trial": trial_id,
        "next_trial": trial_id,
        "pid": None,
        "error": error,
        "ecs_task_id": ecs_task_id or current.get("ecs_task_id"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_json_atomic(path, state)
    with _app_state_cache_lock:
        _app_state_cache.pop(competition, None)
    with _trial_table_cache_lock:
        _trial_table_cache.pop(competition, None)


def requested_trial_count(data: dict[str, list[str]]) -> tuple[int, str]:
    raw_count = clean((data.get("trial_count") or ["1"])[0]) or "1"
    try:
        trial_count = int(raw_count)
    except ValueError:
        return 0, "실행 횟수는 숫자로 입력해주세요."
    if trial_count < 1:
        return 0, "실행 횟수는 1 이상이어야 합니다."
    return trial_count, ""


def pilot_test_mode() -> bool:
    return os.environ.get("RESEARCH_AGENT_PILOT_TEST_MODE", "").strip().casefold() in {"1", "true", "yes", "on"}


def record_insight(
    insight: str,
    *,
    competition: str | None = None,
    author: dict[str, Any] | None = None,
) -> dict[str, Any]:
    insight = insight.strip()
    if not insight:
        return {"ok": False, "message": "인사이트를 입력해주세요."}
    snapshot = app_state(competition=competition)["snapshot"]
    trial_id = snapshot.get("current_trial") or snapshot.get("last_completed_trial") or "trial_001"
    next_trial = snapshot.get("next_trial") or _next_trial_after(str(trial_id)) or "다음"
    result = submit_human_insight(str(snapshot["competition"]), str(trial_id), insight=insight)
    if not result.get("ok"):
        return {"ok": False, "message": result.get("message", "기록 실패")}
    _keep_latest_user_insight(str(snapshot["competition"]), str(trial_id), result.get("data", {}).get("feedback"))
    record = result.get("data", {}).get("insight") or {}
    if author and author.get("user_id") is not None and record.get("insight_id"):
        record = update_user_insight_record(
            str(snapshot["competition"]),
            str(record["insight_id"]),
            author_user_id=int(author["user_id"]),
            author_name=str(author.get("name") or ""),
        ) or record
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    intent = interpretation.get("implementation_intent") if isinstance(interpretation.get("implementation_intent"), dict) else {}
    return {
        "ok": True,
        "message": "\n".join(
            [
                "인사이트:",
                insight,
                "",
                f"- 반영 예정: {next_trial}",
                f"- 적용 개선안: {intent.get('change') or '다음 계획 단계에서 구체화'}",
                f"- 상태: {record.get('status') or 'pending'}",
                f"- 개선축: {record.get('axis') or '해석 대기'}",
            ]
        ),
    }


def record_feedback_response(data: dict[str, list[str]]) -> str:
    request_id = clean((data.get("request_id") or [""])[0])
    answer = clean((data.get("answer") or [""])[0])
    decision = clean((data.get("decision") or [""])[0])
    if not request_id:
        return "피드백 요청이 없습니다."
    if not answer and not decision:
        return "선택지 또는 추가 의견을 입력해주세요."
    answers = {"decision": decision} if decision else {}
    result = respond_to_request(request_id, answers=answers, free_text=answer)
    return "답변을 기록했습니다. 다음 실험에 반영하겠습니다." if result.get("ok") else result.get("message", "기록 실패")


def ask_agent(question: str, *, competition: str | None = None) -> str:
    return str(ask_agent_exchange(question, competition=competition).get("rendered_answer") or "")


def ask_agent_exchange(
    question: str,
    *,
    session_id: str | None = None,
    competition: str | None = None,
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        return {"rendered_answer": "", "history": {}}
    snapshot = app_state(competition=competition)["snapshot"]
    trial_id = snapshot.get("current_trial") or snapshot.get("last_completed_trial")
    return answer_chat_question(
        str(snapshot["competition"]),
        trial_id,
        question,
        session_id=session_id,
    )


def analyze_new_experiment_from_form(data: dict[str, list[str]]) -> tuple[dict[str, Any] | None, str]:
    description = clean((data.get("description") or [""])[0])
    if not description:
        return None, "URL 또는 실험 설명을 입력해주세요."
    research_direction = clean((data.get("research_direction") or [""])[0])
    source_path = clean((data.get("source_path") or [""])[0]) or None
    if aws_deployment_mode() and source_path:
        return None, "배포 앱에서는 새 작업공간에 데이터를 업로드해주세요."
    settings = _propose_new_experiment_settings(description, research_direction, source_path)
    settings = _new_experiment_settings_with_overrides(settings, data)
    proposed_id = str(settings.get("competition") or "")
    if re.fullmatch(r"research-[0-9a-f]{12}", proposed_id):
        registered = _registered_competition_ids()
        suffix = 2
        while settings["competition"] in registered:
            settings["competition"] = f"{proposed_id}-{suffix}"
            suffix += 1
    return settings, "에이전트가 새 실험 설정을 분석했습니다. 필요한 항목을 수정한 뒤 등록하세요."


def create_experiment_from_form(data: dict[str, list[str]]) -> tuple[str, str | None]:
    """Register a new experiment from the analysis form.

    Returns (message, competition) -- competition is None on failure, so
    callers (the JSON registration endpoint) can tell success from failure
    without parsing the message text.
    """
    settings, error = _settings_for_new_experiment_registration(data)
    if error:
        return error, None
    assert settings is not None
    competition = str(settings["competition"])
    result = prepare_workspace(
        competition,
        source_path=settings.get("source_path") or None,
        topic=str(settings.get("topic") or competition),
        platform=str(settings.get("platform") or "kaggle"),
        metric=str(settings.get("metric") or "unknown"),
        objective=str(settings.get("objective") or "maximize"),
        create_workspace=bool(settings.get("create_workspace")),
        target_column=str(settings.get("target_column") or "") or None,
        id_column=str(settings.get("id_column") or "") or None,
        required_data_files=list(settings.get("required_data_files") or []),
    )
    dacon_team_name = clean((data.get("dacon_team_name") or [""])[0])
    if dacon_team_name:
        set_dacon_team_name(competition, dacon_team_name)
    if str(settings.get("platform") or "").casefold() == "dacon":
        try:
            refresh_dacon_competition_docs(competition)
        except Exception:  # noqa: BLE001 - best-effort; must never block registration
            pass
    select_competition(competition)
    _invalidate_experiments_cache()
    container_execution = result.get("container_execution") or {}
    container_status = str(container_execution.get("status") or "확인 필요")
    return (
        f"{competition} 실험을 등록하고 선택했습니다. 상태: {result.get('status')} | "
        f"AWS 작업 준비: {container_status} (2 vCPU / 4 GB / 최대 2시간, 자동 제출 없음)",
        competition,
    )


def register_experiment_for_user(
    data: dict[str, list[str]], user: dict[str, Any] | None
) -> tuple[str, str | None]:
    """Register an experiment and make its creator the active user."""
    settings, error = _settings_for_new_experiment_registration(data)
    if error:
        return error, None
    assert settings is not None
    competition = str(settings["competition"])
    if competition in _registered_competition_ids():
        return "이미 등록된 실험 ID입니다. 다른 실험 ID를 입력해주세요.", None
    message, created_competition = create_experiment_from_form(data)
    if created_competition is None:
        return message, created_competition
    if auth_enabled() and user:
        try:
            initialize_local_auth().record_catalog_activity(
                "experiment_registered", str(user.get("name") or "사용자"), created_competition
            )
        except AuthError:
            # Registration itself succeeded; the catalog event is supplementary.
            pass
    if not auth_enabled() or not user or user.get("role") == "admin":
        return message, created_competition
    try:
        # A newly created experiment is immediately added to its creator's usable set.
        initialize_local_auth().assign_experiment(int(user["user_id"]), created_competition, force=True)
    except AuthError as error:
        return f"{message} 다만 사용자 배정에 실패했습니다: {error}", created_competition
    return f"{message} 등록한 사용자를 이 실험의 현재 사용자로 지정했습니다.", created_competition


def delete_experiment_from_form(data: dict[str, list[str]]) -> str:
    competition = clean((data.get("competition") or [""])[0])
    confirm_text = clean((data.get("confirm_text") or [""])[0])
    if not competition:
        return "삭제할 실험을 찾을 수 없습니다."
    topic = _filesystem_topic(competition) or competition
    expected = f"{topic} 지우기"
    if confirm_text != expected:
        return f'확인 문구가 일치하지 않습니다. "{expected}"를 정확히 입력해주세요.'
    result = delete_experiment(competition)
    _invalidate_experiments_cache()
    return f"{competition} | {topic} 실험을 삭제했습니다." if result.get("ok") else "실험 삭제에 실패했습니다."


def workspace_data_dir(competition: str) -> Path | None:
    """The data/ folder inside a registered experiment's workspace, or None
    if the experiment has no workspace/source path recorded yet (e.g. still
    at needs_project_path -- nothing to upload into until that's resolved).
    """
    record_path = competition_dir(competition) / "workspace_source.json"
    if not record_path.exists():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    source_path = record.get("source_path")
    return Path(source_path) / "data" if source_path else None


def parse_multipart_files(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    """Extract (filename, content) pairs from a multipart/form-data body.

    Python 3.13 removed the `cgi` module (the traditional way to parse
    this), so this is a small hand-rolled parser -- deliberately narrow: it
    only pulls out parts that carry a filename (i.e. actual file uploads),
    ignoring plain form fields, since that's all this endpoint needs.
    """
    boundary_match = re.search(r'boundary="?([^";]+)"?', content_type)
    if not boundary_match:
        return []
    delimiter = b"--" + boundary_match.group(1).encode("utf-8")
    files: list[tuple[str, bytes]] = []
    for raw_part in body.split(delimiter):
        # Each real part is exactly "\r\n<headers>\r\n\r\n<content>\r\n" between
        # delimiters -- strip precisely that one leading/trailing CRLF rather
        # than bytes.strip(b"\r\n"), which would keep eating into content that
        # itself ends in \r or \n (e.g. a CSV's trailing newline).
        part = raw_part
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part == b"--":
            continue
        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            continue
        headers_text = part[:header_end].decode("utf-8", errors="replace")
        content = part[header_end + 4 :]
        filename_match = re.search(r'filename="([^"]*)"', headers_text)
        if not filename_match or not filename_match.group(1):
            continue
        files.append((filename_match.group(1), content))
    return files


def save_uploaded_files(files: list[tuple[str, bytes]], target_dir: Path) -> dict[str, Any]:
    """Write uploaded files into target_dir; .zip files are extracted in
    place instead of being saved as-is. Every path is resolved against
    target_dir and checked to still be inside it before writing, so a
    crafted filename or zip entry (path traversal / zip-slip) can't escape
    the workspace's data folder.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    saved: list[str] = []
    skipped: list[dict[str, str]] = []
    for filename, content in files:
        bare_name = Path(filename).name
        if not bare_name:
            skipped.append({"name": filename, "reason": "invalid_filename"})
            continue
        if bare_name.lower().endswith(".zip"):
            extracted, zip_skipped = _extract_zip_into(content, target_dir, resolved_target)
            saved.extend(extracted)
            skipped.extend(zip_skipped)
            continue
        destination = (target_dir / bare_name).resolve()
        if resolved_target not in destination.parents and destination != resolved_target:
            skipped.append({"name": filename, "reason": "unsafe_path"})
            continue
        destination.write_bytes(content)
        saved.append(str(destination.relative_to(resolved_target)))
    return {"ok": True, "saved": saved, "skipped": skipped}


def _extract_zip_into(content: bytes, target_dir: Path, resolved_target: Path) -> tuple[list[str], list[dict[str, str]]]:
    saved: list[str] = []
    skipped: list[dict[str, str]] = []
    try:
        archive = zipfile.ZipFile(BytesIO(content))
    except zipfile.BadZipFile:
        return saved, [{"name": "<uploaded zip>", "reason": "bad_zip"}]
    for entry in archive.infolist():
        entry_name = entry.filename.replace("\\", "/")
        if entry_name.endswith("/"):
            continue
        destination = (target_dir / entry_name).resolve()
        if resolved_target not in destination.parents:
            skipped.append({"name": entry.filename, "reason": "unsafe_path"})
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.read(entry))
        saved.append(str(destination.relative_to(resolved_target)))
    return saved, skipped


def _settings_for_new_experiment_registration(data: dict[str, list[str]]) -> tuple[dict[str, Any] | None, str | None]:
    description = clean((data.get("description") or [""])[0])
    competition = clean((data.get("competition") or [""])[0])
    if not description and not competition:
        return None, "URL 또는 실험 설명을 입력해주세요."
    base_description = description or competition
    research_direction = clean((data.get("research_direction") or [""])[0])
    source_path = clean((data.get("source_path") or [""])[0]) or None
    if aws_deployment_mode() and source_path:
        return None, "AWS 배포 환경에서는 PC 경로를 등록할 수 없습니다. 새 워크스페이스와 데이터 업로드를 사용해주세요."
    settings = _propose_new_experiment_settings(base_description, research_direction, source_path)
    settings = _new_experiment_settings_with_overrides(settings, data)
    if not settings.get("competition"):
        return None, "실험 ID를 해석하지 못했습니다. 분석 결과에서 실험 ID를 직접 입력해주세요."
    if aws_deployment_mode() and str(settings.get("metric") or "").strip().casefold() in {"", "unknown"}:
        return None, "실험을 등록하기 전에 평가 지표를 입력해주세요."
    return settings, None


def _new_experiment_settings_with_overrides(settings: dict[str, Any], data: dict[str, list[str]]) -> dict[str, Any]:
    updated = dict(settings)
    competition = clean((data.get("competition") or [""])[0])
    if competition:
        updated["competition"] = _normalize_competition_id(competition)
    for key in ["topic", "platform", "metric", "target_column", "id_column", "research_direction", "source_path"]:
        if key not in data:
            continue
        value = clean((data.get(key) or [""])[0])
        if key in {"target_column", "id_column", "research_direction", "source_path"}:
            updated[key] = value or None
        elif value:
            updated[key] = value
    if updated.get("source_path"):
        updated["source_path"] = _normalize_workspace_source_path(str(updated["source_path"]))
    objective = clean((data.get("objective") or [""])[0])
    if objective in {"maximize", "minimize"}:
        updated["objective"] = objective
    elif updated.get("metric") != settings.get("metric"):
        updated["objective"] = _objective_for_metric(updated.get("metric"))
    required_files = [
        item.strip()
        for item in clean((data.get("required_data_files") or [""])[0]).split(",")
        if item.strip()
    ]
    if "required_data_files" in data:
        updated["required_data_files"] = required_files
    create_workspace = clean((data.get("create_workspace") or [""])[0]).lower()
    if aws_deployment_mode():
        updated["create_workspace"] = True
    elif create_workspace:
        updated["create_workspace"] = create_workspace in {"1", "true", "yes", "y", "예"}
    elif updated.get("source_path"):
        updated["create_workspace"] = False
    else:
        updated["create_workspace"] = True
    return updated


def current_user_insight(snapshot: dict[str, Any]) -> str | None:
    competition = str(snapshot.get("competition") or "")
    trial_id = snapshot.get("current_trial") or snapshot.get("last_completed_trial") or "trial_001"
    if not competition:
        return None
    # A user can leave an insight after the current trial has already planned
    # its successor. In that case the feedback is assigned to that successor,
    # rather than the current trial, so use the active insight record as the
    # durable fallback instead of making the dashboard look as though it lost
    # the user's text.
    saved = _latest_user_insight(competition, str(trial_id))
    if saved:
        return saved
    record = latest_user_insight_record(competition)
    return str(record.get("raw_text") or "") if record else None


def execution_quota_for_user(user: dict[str, Any] | None) -> dict[str, Any] | None:
    if not auth_enabled() or not user or user.get("role") != "user" or user.get("user_id") is None:
        return None
    store = initialize_local_auth()
    return store.execution_quota_snapshot(int(user["user_id"])) if store is not None else None


def execution_quota_message(quota: dict[str, Any], requested_count: int = 1) -> str:
    if quota["remaining"] <= 0:
        return (f"오늘 일일 실험 한도({quota['limit']}회)를 모두 사용했습니다. "
                f"현재 {quota['used']}회 실행했습니다. 한국 시간 자정 이후 다시 실행할 수 있습니다.")
    return (f"요청한 {requested_count}회가 오늘 남은 실행 횟수({quota['remaining']}회)를 초과합니다. "
            "실행 횟수를 줄여주세요. 한국 시간 자정에 한도가 초기화됩니다.")


def local_execution_updates() -> bool:
    return not aws_deployment_mode() and not auth_enabled()


def execution_repair_panel(competition: str, loop: dict[str, Any]) -> str:
    repair_panel = ""
    failed_trial = str(loop.get('failed_trial_id') or loop.get("next_trial") or "")
    if str(loop.get("status") or "").casefold() == "failed" and re.fullmatch(r"trial_\d+", failed_trial):
        if failure := saved_execution_failure(competition, failed_trial):
            from .failure_recovery import api_service_blocker
            if blocker := api_service_blocker(failure):
                title = 'API 잔액·사용 한도 확인 필요' if blocker['reason'] == 'api_quota_exhausted' else 'API 인증 확인 필요'
                return (f'<section class="control-next-run"><h3>{escape(failed_trial)} {title}</h3>'
                        '<p class="hint">마지막 API 요청이 거절되어 실험이 중단됐습니다. 코드 수정으로 해결할 수 있는 오류가 아니므로 자동 복구 호출을 하지 않습니다.</p>'
                        f'<p class="hint">{escape(blocker["user_action"])}</p>'
                        '<p class="hint">다시 실행하면 이 회차부터 재시도합니다. 이전 완료 회차는 유지됩니다.</p></section>')
            if failure.get('blocked_stage') == 'execution_evidence':
                detail = ', '.join(map(str, failure.get('issues') or [])) or '계획에 필요한 실행근거를 확인하지 못했습니다.'
                return (f'<section class="control-next-run"><h3>{escape(failed_trial)} 계획·실행근거 확인 필요</h3>'
                        f'<p class="hint">{escape(detail[:480])}</p>'
                        '<p class="hint">다시 실행하면 같은 회차의 계획과 실행근거를 확인하고, 필요한 경우 계획을 한 번 다시 작성합니다. 확인되지 않은 수치를 추측하거나 다음 회차로 건너뛰지 않습니다.</p></section>')
            diagnostic = runtime_failure_context(failure)
            stage = {"train": "학습", "predict": "예측", "test": "테스트", "score": "평가"}.get(
                diagnostic["failed_stage"], "실행"
            )
            details = str(diagnostic["log_tail"] or diagnostic["error"] or diagnostic["matched_pattern"]
                          or ", ".join(map(str, diagnostic["issues"])) or "실행 기록을 확인하세요.")
            blockers = saved_repair_blockers(competition, failed_trial)
            repair_reason = f'<p class="hint">복구가 멈춘 이유 · {escape(blockers[0][:360])}</p>' if blockers else ""
            repair_panel = (f'<section class="control-next-run"><h3>{escape(failed_trial)} {stage} 오류</h3>'
                            f'<p class="hint">{escape(details.splitlines()[-1][:320])}</p>'
                            f'{repair_reason}'
                            '<p class="hint">다시 실행하면 LLM이 마지막 오류를 읽고 이 회차의 코드를 수정합니다.</p></section>')
        elif loop.get("error") == "blocked_planning":
            plan = read_trial_json(trial_dir(competition, failed_trial), "demo_experiment_plan.json")
            detail = ", ".join(map(str, plan.get("issues", []))) or "계획을 확인하세요."
            repair_panel = (f'<section class="control-next-run"><h3>{escape(failed_trial)} 계획 검증 오류</h3>'
                            f'<p class="hint">{escape(detail)}</p>'
                            '<p class="hint">다시 실행하면 같은 회차의 계획을 검증합니다. 실행근거 오류는 제한적으로 다시 계획하며, 해결되지 않으면 이유를 남기고 중단합니다.</p></section>')
    return repair_panel


def execution_summary_cards(snapshot: dict[str, Any]) -> str:
    return (
        metric_card("상태", escape(dashboard_status_label(snapshot.get("state"))), tone=dashboard_status_tone(snapshot.get("state")))
        + metric_card("현재 / 다음 trial", f"{escape(snapshot.get('current_trial') or '-')} / {escape(snapshot.get('next_trial') or '-')}")
        + metric_card("최근 완료", latest_metric(snapshot))
        + metric_card("베스트", best_metric(snapshot))
        + metric_card("피드백 요청", snapshot.get("pending_request_count") or 0)
    )


def execution_trial_version(snapshot: dict[str, Any]) -> str:
    loop = snapshot.get("loop") or {}
    # Starting and running have the same row label. Refresh rows at trial
    # boundaries or when a completed score or best trial changes.
    status = str(loop.get("status") or "").casefold()
    keys = (
        "active" if status in {"starting", "running", "resuming"} else status,
        snapshot.get("current_trial"), snapshot.get("next_trial"), snapshot.get("last_completed_trial"),
        snapshot.get("latest"), snapshot.get("best"),
    )
    return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:20]


def local_execution_update(snapshot: dict[str, Any], previous_version: str) -> dict[str, Any]:
    competition = snapshot["competition"]
    loop = snapshot.get("loop") or {}
    status = str(loop.get("status") or "").casefold()
    version = execution_trial_version(snapshot)
    repair_panel = execution_repair_panel(competition, loop)
    result = {
        "ok": True,
        "active": status in {"starting", "running", "resuming"},
        "status": status,
        "label": dashboard_status_label(snapshot.get("state")),
        "trial": snapshot.get("current_trial") or snapshot.get("next_trial") or "",
        "next_trial": snapshot.get("next_trial") or "계획 확인 중",
        "pending_count": snapshot.get("pending_request_count") or 0,
        "trial_version": version,
        "summary": execution_summary_cards(snapshot),
        "progress": execution_progress_text(snapshot),
        "progress_panel": progress_panel(snapshot),
        "repair": repair_panel,
    }
    if previous_version != version:
        with _trial_table_cache_lock:
            _trial_table_cache.pop(competition, None)
        result["trials"] = trial_table(competition, snapshot=snapshot)
    return result


def render_home(
    payload: dict[str, Any],
    *,
    message: str = "",
    answer: str = "",
    start_error: str = "",
    new_experiment_settings: dict[str, Any] | None = None,
    current_user: dict[str, Any] | None = None,
    can_edit: bool = True,
    assignment: str | None = None,
    force_dashboard_tutorial: bool = False,
) -> str:
    dashboard_design = dashboard_design_version()
    snapshot = payload.get("snapshot") or {}
    experiments = payload.get("experiments") or []
    pending = payload.get("pending_requests") or []
    existing_insight = payload.get("existing_insight")
    if not can_edit:
        pending = []
        existing_insight = None
    competition = str(snapshot.get("competition") or selected_competition())
    loop_status = str((snapshot.get("loop") or {}).get("status") or "").casefold()
    execution_active = loop_status in {"starting", "running", "resuming"}
    local_updates = local_execution_updates()
    repair_panel = execution_repair_panel(competition, snapshot.get("loop") or {}) if can_edit and not aws_deployment_mode() else ""
    persistent_insight = (
        ""
        if message.startswith("인사이트:\n")
        else persistent_insight_notice(existing_insight, snapshot, current_user=current_user)
    )
    quota = execution_quota_for_user(current_user)
    show_dashboard_tutorial = bool(
        auth_enabled()
        and current_user
        and current_user.get("user_id") is not None
        and competition
        and (
            force_dashboard_tutorial
            or not initialize_local_auth().has_completed_tutorial(
                int(current_user["user_id"]), EXPERIMENT_DASHBOARD_TUTORIAL_ID
            )
        )
    )
    quota_metric = ""
    quota_note = ""
    quota_start_disabled = ""
    quota_trial_max = f' max="{MAX_ECS_TRIALS_PER_REQUEST}"' if aws_deployment_mode() else ""
    quota_continuous_disabled = ""
    quota_form_attributes = ""
    start_request_id = secrets.token_urlsafe(18)
    if quota is not None:
        quota_form_attributes = (
            f' data-quota-remaining="{quota["remaining"]}"'
            f' data-quota-message="{escape(execution_quota_message(quota))}"'
        )
        quota_metric = metric_card("오늘 실행", f"{quota['used']} / {quota['limit']}회 · 남은 {quota['remaining']}회")
        quota_note = (
            f'<p class="interaction-boundary">오늘 {quota["used"]} / {quota["limit"]}회 실행했습니다. '
            f'남은 횟수는 {quota["remaining"]}회이며 한국 시간 자정에 초기화됩니다.</p>'
        )
        quota_trial_max = f' max="{min(quota["remaining"], MAX_ECS_TRIALS_PER_REQUEST)}"'
        quota_continuous_disabled = " disabled"
        if quota["remaining"] == 0:
            quota_start_disabled = " disabled"
    dashboard_switch = ""
    new_experiment_modal = ""
    if not aws_deployment_mode():
        dashboard_switch = (
            '<form method="get" action="/" class="header-experiment-switch">'
            '<label for="dashboard-experiment">실험 바꾸기</label>'
            f'<select id="dashboard-experiment" name="competition">{experiment_options(experiments, snapshot.get("competition"))}</select>'
            '<button>보기</button></form>'
        )
        new_experiment_modal = f'''<div class="modal-backdrop" id="new-experiment-modal" {"" if new_experiment_settings else "hidden"}>
        <section class="modal modal-large" role="dialog" aria-modal="true" aria-labelledby="new-experiment-title">
          <div class="modal-head"><div><p class="eyebrow">New Experiment</p><h2 id="new-experiment-title">새 실험 등록</h2></div><button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button></div>
          <p class="registration-note">등록은 작업공간과 데이터 요구사항을 준비하고 실험을 선택하는 단계입니다. trial_001은 자동으로 실행되지 않습니다.</p>
          {new_experiment_panel(new_experiment_settings)}
        </section>
      </div>'''
    return page(
        title="Research Agent",
        body=f"""
    <main class="catalog-v2-shell dashboard-v2-shell dashboard-design-{dashboard_design}">
      <aside class="catalog-v2-sidebar" aria-label="주요 메뉴">
        <a class="catalog-v2-logo-mark" href="/experiments" aria-label="Research Agent">RA</a>
        <nav>
          {my_experiments_sidebar_menu(current_user, active=True)}
          {announcements_sidebar_menu()}
          <a href="/experiments" title="실험 목록"><span aria-hidden="true">&#9776;</span><b>실험 목록</b></a>
          <a href="/admin/access" title="실험 관리"><span aria-hidden="true">&#9881;</span><b>실험 관리</b></a>
        </nav>
      </aside>
      <section class="catalog-v2-main">
      <header class="catalog-v2-header">
        <a class="catalog-v2-brand" href="/experiments"><span aria-hidden="true"></span><strong>Research Agent</strong></a>
        <nav class="dashboard-actions catalog-v2-actions" id="experiment-dashboard-actions" aria-label="대시보드 작업">
          {user_session_controls(current_user)}
          <a class="primary-catalog-link" href="/experiments">실험 목록</a>
          <span class="dashboard-desktop-utilities"><a href="/?{urlencode({'competition': competition})}">새로고침</a>{admin_settings_link(current_user)}</span>
          <details class="dashboard-mobile-utilities"><summary>더보기</summary><div><a href="/?{urlencode({'competition': competition})}">새로고침</a>{admin_settings_link(current_user)}</div></details>
          {'' if aws_deployment_mode() else admin_access_link(current_user)}
          {('<button type="button" class="secondary" id="experiment-control-button" data-open-modal="control-modal">실험 제어</button>' if can_edit else '')}
          {('' if aws_deployment_mode() else '<button type="button" data-open-modal="new-experiment-modal">새 실험 등록</button>')}
          {('<button type="button" id="experiment-insight-button" data-open-modal="insight-modal">다음 실험 인사이트</button>' if can_edit else '')}
          {(f'<a href="/paper-review?{urlencode({"competition": competition})}">논문 검토</a>' if can_edit and review_root() is not None else '')}
          {(f'<button type="button" id="experiment-feedback-button" data-open-modal="feedback-modal" {"disabled" if not pending else ""}>피드백 요청 ({len(pending)})</button>' if can_edit else '')}
          {('' if aws_deployment_mode() else '<button type="button" class="danger" data-open-modal="delete-modal">실험 지우기</button>')}
        </nav>
      </header>
      <div class="catalog-v2-content dashboard-shell experiment-dashboard">
      <input type="hidden" id="current-competition" value="{escape(competition)}">
      <input type="hidden" id="execution-active" value="{'1' if execution_active else '0'}"
        data-local-refresh="{'1' if local_updates else '0'}"
        data-trial-version="{execution_trial_version(snapshot) if local_updates else ''}"
        data-status="{escape(loop_status)}" data-trial="{escape(snapshot.get('current_trial') or snapshot.get('next_trial') or '')}">
      <header class="app-header dashboard-v2-title">
        <div>
          <p class="eyebrow">Research Agent</p>
          <div class="dashboard-tutorial-heading">
            <h1>현재 실험 대시보드</h1>
            {tutorial_help_link("/?" + urlencode({"competition": competition, "tutorial": "1"}), "대시보드")}
          </div>
          <p class="subtitle">{escape(snapshot.get("competition") or "-")} | {escape(snapshot.get("topic") or "-")}</p>
          {competition_page_link(competition)}
          {dashboard_switch}
        </div>
      </header>

      {notice(message)}
      <div class="start-request-notice{' local-execution-notice' if local_updates else ''}" id="start-request-notice" role="status" hidden>실행 요청을 전송했습니다. 작업이 시작되는 동안 대시보드에서 상태를 확인할 수 있습니다.</div>
      {render_queue_panel(competition) if _execution_queue is not None and current_user else ''}
      {experiment_access_notice(can_edit, assignment, competition, current_user)}
      {persistent_insight if can_edit else ''}

      <section class="summary-grid" id="experiment-summary" aria-label="현재 실험 요약">
        <div id="execution-summary-cards" class="execution-summary-cards">
          {execution_summary_cards({**snapshot, "pending_request_count": len(pending)})}
        </div>
        {quota_metric}
        {metric_card(
            "제출 한도",
            '<span id="dacon-submission-limit-value">-</span> '
            '<button type="button" class="secondary" data-open-modal="dacon-limit-modal" id="dacon-submission-limit-edit-toggle" hidden>설정</button>'
            '<div id="dacon-submission-limit-reset-hint" class="hint"></div>',
        )}
      </section>

      <div id="execution-progress-container">{progress_panel(snapshot)}</div>

      <section class="dashboard-content">
        <article class="panel" id="trial-list-panel">
          <div class="panel-head">
            <div>
              <h2>Trial 목록</h2>
              <p>로컬·제출 점수와 개선축을 비교하고 각 trial 산출물을 확인합니다.</p>
            </div>
          </div>
          <div id="execution-trial-list">{trial_table(competition, snapshot=snapshot, can_edit=can_edit)}</div>
        </article>

        <article class="panel">
          <details>
            <summary>폴더 / DB 위치</summary>
            {locations_panel(competition, snapshot)}
          </details>
        </article>
      </section>

      <div class="modal-backdrop" id="control-modal" {"" if start_error else "hidden"}>
        <section class="modal experiment-control-dialog" role="dialog" aria-modal="true" aria-labelledby="control-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow">{escape(competition)}</p>
              <h2 id="control-modal-title">실험 제어</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <div class="control-split">
          <div class="control-run-settings">
          <form method="post" action="/action" class="stack" id="start-experiment-form"{quota_form_attributes}>
            {hidden("action", "start")}
            {hidden("competition", competition)}
            {hidden("start_request_id", start_request_id)}
            <label>자동 실험 시작</label>
            <div class="trial-count-control">
              <input name="trial_count" type="number" min="1" value="1"{quota_trial_max} aria-label="실행 횟수" data-trial-count{quota_start_disabled}>
              <div class="trial-count-steps">
                <button type="button" class="secondary trial-count-step" data-trial-step="1" aria-label="실행 횟수 늘리기" title="실행 횟수 늘리기"{quota_start_disabled}><span aria-hidden="true">&#9650;</span></button>
                <button type="button" class="secondary trial-count-step" data-trial-step="-1" aria-label="실행 횟수 줄이기" title="실행 횟수 줄이기"{quota_start_disabled}><span aria-hidden="true">&#9660;</span></button>
              </div>
            </div>
            {quota_note}
            <p class="hint">시작하기 전에 데이터 파일, 예측할 열, 평가 지표가 실험 목표와 맞는지 확인하세요.</p>
            <div id="start-quota-notice" class="quota-limit-notice" role="alert" tabindex="-1" {"" if start_error else "hidden"}>{escape(start_error)}</div>
            <label class="check"><input type="checkbox" name="continuous" value="1" data-continuous-toggle{quota_continuous_disabled}> 중단 요청 전까지 계속 진행</label>
          </form>
          <label class="check" id="dacon-auto-submit-row" hidden>
            <input type="checkbox" id="dacon-auto-submit-checkbox"> 자동 제출 허용 (제출 한도가 있는 대회)
          </label>
          <section class="control-next-run"><h3>이번 실행</h3><dl>
            <div><dt>다음 회차</dt><dd id="control-next-trial">{escape(str(snapshot.get("next_trial") or "계획 확인 중"))}</dd></div>
            <div><dt>실행 방식</dt><dd id="control-run-mode">지정 횟수 후 종료</dd></div>
            <div><dt>남은 일일 횟수</dt><dd>{str(quota["remaining"]) + "회" if quota else "제한 없음"}</dd></div>
          </dl></section>
          <div id="execution-repair">{repair_panel}</div>
          </div>
          <aside class="control-history"><h3>이전 회차 사용량</h3>
            <div id="control-history-body" aria-live="polite"><p class="control-empty">사용량 기록을 불러오는 중입니다.</p></div>
            <button type="button" class="secondary control-history-retry" id="control-history-retry" hidden>다시 불러오기</button>
          </aside>
          </div>
          <div class="control-actions divided">
            <form method="post" action="/action" id="stop-experiment-form">
              {hidden("action", "stop")}
              {hidden("competition", competition)}
              <button class="danger">현재 실험 중단 요청</button>
            </form>
            <button type="submit" form="start-experiment-form">{'오류 확인 후 다시 실행' if repair_panel else '시작'}</button>
          </div>
        </section>
      </div>

      {new_experiment_modal}

      <div class="modal-backdrop" id="feedback-modal" hidden>
        <section class="modal modal-large" role="dialog" aria-modal="true" aria-labelledby="feedback-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow">Human Review</p>
              <h2 id="feedback-modal-title">피드백 요청</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <p class="interaction-boundary">에이전트가 자율적으로 확정할 수 없는 연구 판단만 요청합니다. 선택 결과는 현재 실행을 다시 돌리지 않고 다음 계획 단계에 반영됩니다.</p>
          {pending_list(pending, competition=competition)}
        </section>
      </div>

      {delete_experiment_modal(snapshot, include_delete=not aws_deployment_mode())}

      <div class="modal-backdrop" id="insight-modal" hidden>
        <section class="modal modal-large insight-modal" role="dialog" aria-modal="true" aria-labelledby="insight-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow">Research Insight</p>
              <h2 id="insight-modal-title">다음 실험 인사이트</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <p class="insight-lead">현재 trial은 그대로 두고 다음 계획 단계에 반영합니다.</p>
          <p class="insight-description">코드 작성 전 계획 회차가 있으면 해당 계획을 수정하고, 실행 중이면 다음 trial 계획에 반영합니다.</p>
          <p class="interaction-boundary">명시적으로 저장한 인사이트만 다음 계획 단계의 입력으로 기록됩니다.</p>
          {insight_hint(existing_insight, snapshot, current_user=current_user)}
          <form method="post" action="/action" class="stack insight-form">
            {hidden("action", "insight")}
            {hidden("competition", competition)}
            <textarea name="insight" placeholder="다음 회차에 반영할 요청을 입력하세요. 독립적인 변경을 여러 개 적으면 순서대로 한 회차씩 적용합니다. 새 입력은 기존 미처리 요청을 대체합니다."></textarea>
            <button>인사이트 남기기</button>
          </form>
        </section>
      </div>

      <div class="modal-backdrop" id="trial-detail-modal" hidden>
        <section class="modal modal-large trial-detail-dialog" role="dialog" aria-modal="true" aria-labelledby="trial-detail-title">
          <div class="modal-head"><h2 id="trial-detail-title">회차 상세</h2><button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button></div>
          <div id="trial-detail-body" aria-live="polite"></div>
        </section>
      </div>
      <div class="modal-backdrop" id="artifact-modal" hidden>
        <section class="modal modal-large" role="dialog" aria-modal="true" aria-labelledby="artifact-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow" id="artifact-modal-path"></p>
              <h2 id="artifact-modal-title">산출물</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <pre class="document-view" id="artifact-modal-body"></pre>
        </section>
      </div>
      {floating_chat(answer, competition=competition) if can_edit else ''}
      {qa_widget() if current_user else ''}
      {experiment_dashboard_tutorial(can_edit=can_edit) if show_dashboard_tutorial else ''}
      </div>
      </section>
    </main>
""",
    )


def new_experiment_panel(
    settings: dict[str, Any] | None = None,
    *,
    action_url: str = "/action",
    success_path: str = "/",
) -> str:
    if not settings:
        source_input = (
            '<p class="hint">AWS에서는 새 워크스페이스를 만들고 아래 단계에서 데이터를 업로드합니다.</p>'
            if aws_deployment_mode()
            else '<input name="source_path" placeholder="기존 로컬 프로젝트 경로가 있으면 입력하세요. 없으면 비워두세요.">'
        )
        return f"""
            <form method="post" action="{escape(action_url)}" class="stack nested-form" autocomplete="off">
              <p class="hint">대회 URL을 붙여넣거나 연구 목표를 자연어로 설명하면 에이전트가 실험 ID, 컬럼, 평가 지표, 데이터 파일을 먼저 추론합니다.</p>
              <label for="new-experiment-description">URL 또는 실험을 설명해주세요.</label>
              <textarea id="new-experiment-description" name="description" autocomplete="off" placeholder="예: https://www.kaggle.com/competitions/titanic 또는 고객 이탈 예측 실험을 하고 싶어" required></textarea>
              <input name="research_direction" autocomplete="off" placeholder="추가 연구 방향이나 선호가 있으면 입력하세요. 없으면 비워두세요.">
              {source_input}
              <button name="action" value="new_experiment_analyze">분석하기</button>
            </form>
        """
    files = ", ".join(settings.get("required_data_files") or [])
    create_workspace = "1" if settings.get("create_workspace") else "0"
    raw_metric = str(settings.get("metric") or "").strip()
    metric = "" if raw_metric.casefold() == "unknown" else raw_metric
    objective = str(settings.get("objective") or "") if metric else ""
    objective_options = "".join(
        f'<option value="{item}" {"selected" if objective == item else ""}>{label}</option>'
        for item, label in [("", "지표에 따라 결정"), ("maximize", "높을수록 좋음"), ("minimize", "낮을수록 좋음")]
    )
    workspace_options = "".join(
        f'<option value="{value}" {"selected" if create_workspace == value else ""}>{label}</option>'
        for value, label in [("1", "새 워크스페이스 생성"), ("0", "기존 경로 사용")]
    )
    workspace_field = (
        hidden("create_workspace", "1")
        if aws_deployment_mode()
        else f'<div class="field"><label for="new-experiment-workspace">워크스페이스</label>'
        f'<select id="new-experiment-workspace" name="create_workspace">{workspace_options}</select></div>'
    )
    platform = str(settings.get("platform") or "kaggle")
    platform_options = "".join(
        f'<option value="{value}" {"selected" if platform == value else ""} {"disabled" if disabled else ""}>{label}</option>'
        for value, label, disabled in [
            ("local_research", "로컬연구 (준비 중)", True),
            ("kaggle", "캐글", False),
            ("dacon", "데이콘", False),
        ]
    )
    source_input = (
        '<p class="hint">등록할 때 배포 앱에 새 작업공간을 만듭니다. 사용할 데이터는 아래에서 업로드하세요.</p>'
        if aws_deployment_mode()
        else f'<input name="source_path" value="{escape(settings.get("source_path") or "")}" placeholder="기존 로컬 프로젝트 경로">'
    )
    return f"""
            <form method="post" action="{escape(action_url)}" class="stack nested-form" id="new-experiment-register-form" data-success-path="{escape(success_path)}" autocomplete="off">
              <p class="hint">에이전트 분석 결과를 확인하고 필요한 항목만 수정하세요. 등록 후 이 실험이 현재 선택된 실험으로 바뀝니다.</p>
              <label for="new-experiment-description">URL 또는 실험을 설명해주세요.</label>
              <textarea id="new-experiment-description" name="description" autocomplete="off" required>{escape(settings.get("description") or "")}</textarea>
              <input name="research_direction" autocomplete="off" value="{escape(settings.get("research_direction") or "")}" placeholder="추가 연구 방향">
              {source_input}

              <div class="analysis-box">
                <strong>에이전트 분석 결과</strong>
                <ul>
                  <li>실험 ID: {escape(settings.get("competition") or "-")}</li>
                  <li>주제명: {escape(settings.get("topic") or "-")}</li>
                  <li>예측할 열: {escape(settings.get("target_column") or "사용자 확인 필요")}</li>
                  <li>행 ID 열: {escape(settings.get("id_column") or "데이터에서 확인")}</li>
                  <li>평가 지표: {escape(metric or "사용자 확인 필요")}</li>
                  <li>필수 데이터 파일: {escape(files or "-")}</li>
                </ul>
              </div>

              <div class="two">
                <div class="field">
                  <label for="new-experiment-competition">실험 ID</label>
                  <input id="new-experiment-competition" name="competition" value="{escape(settings.get("competition") or "")}" placeholder="실험 ID">
                </div>
                <div class="field">
                  <label for="new-experiment-topic">주제명</label>
                  <input id="new-experiment-topic" name="topic" value="{escape(settings.get("topic") or "")}" placeholder="주제명">
                </div>
              </div>
              <div class="two">
                <div class="field">
                  <label for="new-experiment-platform">플랫폼</label>
                  <select id="new-experiment-platform" name="platform">{platform_options}</select>
                </div>
                {workspace_field}
              </div>
              <div class="two">
                <div class="field">
                  <label for="new-experiment-dacon-team">데콘 팀명 (선택)</label>
                  <input id="new-experiment-dacon-team" name="dacon_team_name" value="{escape(settings.get("dacon_team_name") or "")}" placeholder="비워두면 로컬로만 진행 (제출 없음)">
                </div>
              </div>
              <div class="two">
                <div class="field">
                  <label for="new-experiment-metric">평가지표</label>
                  <input id="new-experiment-metric" name="metric" value="{escape(metric)}" placeholder="예: RMSE, Accuracy" {"required" if aws_deployment_mode() else ""}>
                </div>
                <div class="field">
                  <label for="new-experiment-objective">목표 방향</label>
                  <select id="new-experiment-objective" name="objective">{objective_options}</select>
                </div>
              </div>
              <div class="two">
                <div class="field">
                  <label for="new-experiment-target-column">예측할 열 (타깃 컬럼)</label>
                  <input id="new-experiment-target-column" name="target_column" value="{escape(settings.get("target_column") or "")}" placeholder="예: 대여량을 담은 count 열">
                </div>
                <div class="field">
                  <label for="new-experiment-id-column">ID 컬럼</label>
                  <input id="new-experiment-id-column" name="id_column" value="{escape(settings.get("id_column") or "")}" placeholder="ID 컬럼">
                </div>
              </div>
              <p class="hint new-experiment-schema-help">실행하기 전에 예측할 열과 평가 지표를 확인하세요. 예측할 열은 업로드한 데이터에서 감지할 수 있습니다.</p>
              <div class="field">
                <label for="new-experiment-data-files">필수 데이터 파일</label>
                <input id="new-experiment-data-files" name="required_data_files" value="{escape(files)}" placeholder="필수 데이터 파일, 예: train.csv,test.csv">
              </div>
              <div class="field">
                <label>데이터 업로드 (선택)</label>
                <p class="hint">csv 등 개별 파일은 그대로, zip 파일은 등록 시 자동으로 압축이 풀립니다 (파일이 많은 폴더는 압축해서 올려주세요). 등록 버튼을 눌러야 실제로 저장됩니다.</p>
                <div id="upload-drop-zone" class="upload-drop-zone" tabindex="0">
                  <p>여기로 파일을 드래그하거나 클릭해서 선택하세요.</p>
                  <input type="file" id="upload-file-input" multiple hidden>
                </div>
                <ul id="upload-file-list" class="upload-file-list"></ul>
              </div>
              <div class="button-row two">
                <button class="secondary" name="action" value="new_experiment_analyze" formnovalidate>분석 다시 하기</button>
                <button name="action" value="new_experiment">등록</button>
              </div>
              <p id="register-status" class="hint" role="status"></p>
            </form>
        """


def delete_experiment_modal(snapshot: dict[str, Any], *, include_delete: bool = True) -> str:
    competition = str(snapshot.get("competition") or "")
    topic = str(snapshot.get("topic") or competition or "-")
    expected_text = f"{topic} 지우기"
    delete_modal = f"""
      <div class="modal-backdrop" id="delete-modal" hidden>
        <section class="modal" role="dialog" aria-modal="true" aria-labelledby="delete-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow">Delete Experiment</p>
              <h2 id="delete-modal-title">실험 지우기</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <div id="delete-step-confirm">
            <p><strong>{escape(topic)}</strong> 실험을 지우시겠습니까?</p>
            <p class="hint">실험에 관련된 모든 파일과 기록(trial, 산출물, 채팅 이력 포함)이 영구적으로 삭제되며 되돌릴 수 없습니다.</p>
            <div class="button-row two">
              <button type="button" class="secondary" data-close-modal>No</button>
              <button type="button" class="danger" id="delete-step-yes">Yes</button>
            </div>
          </div>
          <div id="delete-step-type" hidden>
            <p>정말로 삭제하려면 아래에 <strong>{escape(expected_text)}</strong>를 정확히 입력하세요.</p>
            <form method="post" action="/action" class="stack" id="delete-experiment-form">
              {hidden("action", "delete_experiment")}
              {hidden("competition", competition)}
              <input name="confirm_text" id="delete-confirm-input" placeholder="{escape(expected_text)}" autocomplete="off">
              <div class="button-row two">
                <button type="button" class="secondary" id="delete-step-back">취소</button>
                <button type="submit" class="danger" id="delete-confirm-submit" disabled data-expected="{escape(expected_text)}">지우기</button>
              </div>
            </form>
          </div>
        </section>
      </div>

    """ if include_delete else ""
    return delete_modal + """
      <div class="modal-backdrop" id="dacon-limit-modal" hidden>
        <section class="modal" role="dialog" aria-modal="true" aria-labelledby="dacon-limit-modal-title">
          <div class="modal-head">
            <div>
              <p class="eyebrow">DACON</p>
              <h2 id="dacon-limit-modal-title">제출 한도 설정</h2>
            </div>
            <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button>
          </div>
          <p class="hint">하루 제출 가능 횟수를 직접 입력합니다. 자동으로 확인된 값보다 우선 적용됩니다.</p>
          <div class="stack">
            <input type="number" min="1" id="dacon-submission-limit-input" placeholder="예: 5">
            <div class="button-row two">
              <button type="button" class="secondary" data-close-modal>취소</button>
              <button type="button" id="dacon-submission-limit-save">저장</button>
            </div>
          </div>
        </section>
      </div>
    """


def floating_chat(answer: str = "", *, competition: str | None = None) -> str:
    initial_messages = (
        '<div class="chat-message agent">궁금한 점을 물어보세요. 현재 선택된 실험의 '
        "사용자용 산출물과 내부 기록을 기준으로 답변합니다.</div>"
        + answer_block(answer)
    )
    chat_status = _chat_status_label()
    return f"""
      <button type="button" class="chat-fab" id="chat-fab" data-label="AI 채팅" aria-label="에이전트 채팅 열기" aria-controls="chat-widget" aria-expanded="false">AI</button>
      <section class="chat-widget" id="chat-widget" aria-label="에이전트 채팅" hidden>
        <button type="button" class="chat-resize-handle" id="chat-resize-handle" aria-label="채팅창 크기 조절" title="드래그하여 채팅창 크기 조절"></button>
        <header class="chat-widget-head">
          <div>
            <strong>Research Agent</strong>
            <span>{escape(chat_status)}</span>
          </div>
          <button type="button" class="chat-close" id="chat-close" aria-label="채팅 닫기">x</button>
        </header>
        <p class="chat-boundary">읽기 전용 · 대화는 실험 계획, 코드, 점수, 연구 판단을 변경하지 않습니다.</p>
        <div class="chat-history-toolbar">
          <select id="chat-session-select" aria-label="이전 대화 선택" disabled>
            <option value="">대화 불러오는 중</option>
          </select>
          <button type="button" class="chat-new-session" id="chat-new-session" aria-label="새 대화" title="새 대화">+</button>
        </div>
        <div class="chat-log" id="chat-log" aria-live="polite">
          {initial_messages}
        </div>
        <form method="post" action="/api/question" class="chat-form" id="question-form">
          {hidden("competition", competition or "")}
          <textarea name="question" rows="2" placeholder="메시지를 입력하세요. Enter 전송, Shift+Enter 줄바꿈"></textarea>
          <button type="submit">질문하기</button>
        </form>
      </section>
"""


def qa_widget() -> str:
    return """
      <button type="button" class="qa-fab" id="qa-fab" aria-label="운영자 Q&A 열기" aria-controls="qa-widget" aria-expanded="false"><span>운영자</span><span>Q&amp;A</span><span class="qa-unread-badge" id="qa-unread-badge" hidden aria-label="새 답변"></span></button>
      <section class="qa-widget" id="qa-widget" aria-label="운영자 Q&amp;A" hidden>
        <header class="chat-widget-head">
          <div>
            <strong>운영자 Q&amp;A</strong>
            <span>질문, 사용 후기, 버그 제보를 운영자에게 보냅니다</span>
          </div>
          <button type="button" class="chat-close" id="qa-close" aria-label="닫기">x</button>
        </header>
        <div class="chat-log" id="qa-log" aria-live="polite"></div>
        <form class="chat-form" id="qa-form">
          <textarea name="qa_question" rows="2" placeholder="질문, 사용 후기, 버그 제보를 남겨주세요. API 키 등 민감정보는 입력하지 마세요."></textarea>
          <button type="submit">보내기</button>
        </form>
      </section>
      <script type="application/json" aria-hidden="true">
        (() => {
          // The page-level script initializes this widget. Kept inert here so
          // catalog and dashboard share the same client behavior.
          if (true) return;
          const qaFab = document.getElementById("qa-fab");
          const qaWidget = document.getElementById("qa-widget");
          const qaClose = document.getElementById("qa-close");
          const qaLog = document.getElementById("qa-log");
          const qaForm = document.getElementById("qa-form");
          const renderQuestions = (questions) => {
            if (!qaLog) return;
            qaLog.replaceChildren();
            if (!questions.length) {
              const empty = document.createElement("p");
              empty.className = "empty";
              empty.textContent = "아직 보낸 문의가 없습니다.";
              qaLog.appendChild(empty);
              return;
            }
            questions.forEach((item) => {
              const card = document.createElement("div");
              card.className = "qa-item";
              if (item.user_name) {
                const user = document.createElement("span");
                user.className = "qa-user";
                user.textContent = item.user_name;
                card.appendChild(user);
              }
              const question = document.createElement("p");
              question.textContent = item.question || "";
              card.appendChild(question);
              const status = document.createElement("span");
              status.className = `qa-status ${item.answer ? "answered" : "pending"}`;
              status.textContent = item.answer ? "답변 완료" : "답변 대기중";
              card.appendChild(status);
              if (item.answer) {
                const answer = document.createElement("div");
                answer.className = "qa-answer";
                answer.textContent = item.answer;
                card.appendChild(answer);
              }
              qaLog.appendChild(card);
            });
          };
          const loadQuestions = async () => {
            try {
              const response = await fetch("/api/qa/list");
              const payload = await response.json();
              renderQuestions(Array.isArray(payload.questions) ? payload.questions : []);
            } catch (error) {
              renderQuestions([]);
            }
          };
          const setOpen = (open) => {
            if (!qaWidget || !qaFab) return;
            qaWidget.hidden = !open;
            qaFab.setAttribute("aria-expanded", open ? "true" : "false");
            if (open) loadQuestions();
          };
          qaFab?.addEventListener("click", () => setOpen(qaWidget?.hidden));
          qaClose?.addEventListener("click", () => setOpen(false));
          qaForm?.addEventListener("submit", async (event) => {
            event.preventDefault();
            const textarea = qaForm.querySelector("textarea[name='qa_question']");
            const button = qaForm.querySelector("button");
            const question = (textarea?.value || "").trim();
            if (!question) return;
            if (button) button.disabled = true;
            try {
              const response = await fetch("/api/qa/send", {
                method: "POST",
                headers: {"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
                body: new URLSearchParams({qa_question: question}),
              });
              const payload = await response.json();
              if (!response.ok || !payload.ok) alert(payload.message || "문의 전송에 실패했습니다.");
              else {
                textarea.value = "";
                await loadQuestions();
              }
            } catch (error) {
              alert("문의 전송 중 오류가 발생했습니다.");
            } finally {
              if (button) button.disabled = false;
            }
          });
        })();
      </script>
"""


def _chat_history_for_render(competition: str | None) -> dict[str, Any]:
    if not competition:
        return {"sessions": [], "active_session": None, "messages": []}
    try:
        return chat_history_snapshot(competition)
    except Exception:
        return {"sessions": [], "active_session": None, "messages": []}


def _chat_session_options(sessions: list[dict[str, Any]], active_session_id: str) -> str:
    options = []
    for session in sessions:
        session_id = str(session.get("session_id") or "")
        title = str(session.get("title") or "새 대화")
        selected = " selected" if session_id == active_session_id else ""
        options.append(
            f'<option value="{escape(session_id)}"{selected}>{escape(title)}</option>'
        )
    return "".join(options)


def _chat_messages_html(messages: list[dict[str, Any]]) -> str:
    blocks = []
    for message in messages:
        role = str(message.get("role") or "system")
        if role not in {"user", "assistant", "system"}:
            role = "system"
        css_role = "agent" if role == "assistant" else role
        trial_id = str(message.get("trial_id") or "")
        meta = f'<small class="chat-message-meta">{escape(trial_id)}</small>' if trial_id else ""
        blocks.append(
            f'<div class="chat-message {css_role}">'
            f'<span>{escape(message.get("content") or "")}</span>{meta}</div>'
        )
    return "".join(blocks)


def _chat_status_label() -> str:
    if str(os.environ.get("RESEARCH_AGENT_CHAT_DEMO_MODE") or "").strip().lower() in {"1", "true", "yes", "on"}:
        return "DEMO · API 없이 로컬 근거로 답변"
    if os.environ.get("OPENAI_API_KEY"):
        return "현재 실험 기준 · 저비용 LLM"
    return "현재 실험 기준 · 로컬 근거 모드"


def latest_metric(snapshot: dict[str, Any]) -> str:
    latest = snapshot.get("latest") or {}
    return (
        f"{escape(snapshot.get('last_completed_trial') or latest.get('trial_id') or '-')}<br>"
        f"<span>로컬 {escape(_compact_score(latest.get('local_score')))} / 제출 {escape(_compact_score(latest.get('lb_score')))}</span>"
    )


def best_metric(snapshot: dict[str, Any]) -> str:
    best = snapshot.get("best") or {}
    return (
        f"{escape(best.get('trial_id') or '-')}<br>"
        f"<span>로컬 {escape(_compact_score(best.get('local_score')))} / 제출 {escape(_compact_score(best.get('lb_score')))}</span>"
    )


def execution_progress_text(snapshot: dict[str, Any]) -> str:
    if not (snapshot.get("loop") or {}):
        progress = ""
    else:
        text = render_status_text(snapshot)
        progress = text.split("\n\n", 1)[1] if "\n\n" in text else ""
    return progress or "현재 표시할 진행 로그가 없습니다."


def progress_panel(snapshot: dict[str, Any]) -> str:
    competition = str(snapshot.get("competition") or "")
    # Prefer whatever is actually running; once nothing is, show the trial
    # that most recently finished rather than the next one, which has not
    # run yet and so never has anything for render_execution_progress to
    # read -- `next_trial` is the last resort, not the default.
    trial_id = (
        snapshot.get("current_trial")
        or ((snapshot.get('loop') or {}).get('failed_trial_id') or snapshot.get('next_trial')
            if (snapshot.get('loop') or {}).get('status') == 'failed' else None)
        or snapshot.get("last_completed_trial")
        or snapshot.get("next_trial")
    )
    if competition and trial_id:
        from .execution_progress_view import render_execution_progress
        rich = render_execution_progress(competition, str(trial_id))
        if rich:
            return rich
    return f"""
      <section class="progress-panel">
        <h2>진행 로그</h2>
        <pre id="execution-progress">{escape(execution_progress_text(snapshot))}</pre>
      </section>
"""


def trial_table(
    competition: str,
    *,
    snapshot: dict[str, Any] | None = None,
    can_edit: bool = True,
) -> str:
    try:
        data = _cached_trial_table_data(competition)
    except Exception as exc:
        return f'<p class="empty">Trial 목록을 불러오지 못했습니다: {escape(exc)}</p>'
    rows = list(data["rows"])
    if not rows:
        hint = " 데이터와 설정을 확인한 뒤 실험 제어에서 첫 회차를 시작하세요." if can_edit else ""
        return f'<p class="empty">실행한 실험이 아직 없습니다.{hint}</p>'
    rows = sorted(rows, key=_trial_sort_value, reverse=True)
    user_artifacts_by_trial = data["user_artifacts_by_trial"]
    insight_trials = data["insight_trials"]
    insight_by_trial = data["insight_by_trial"]
    submission_by_trial = data["submission_by_trial"]
    submission_held = submission_is_held(competition)
    from .execution_profile import is_personal_profile
    personal = is_personal_profile(_load_profile_safely(competition))
    body = []
    mobile_cards = []
    for row in rows:
        trial_id = str(row.get("trial_id") or "-")
        status = str(row.get("status") or "")
        display_status = _effective_trial_status(trial_id, status, snapshot or {})
        is_planned = status.casefold() in {"planned", "ready"}
        detail_button = (
            f'<button type="button" class="secondary" data-open-trial-detail="{escape(trial_id)}"'
            f' data-detail-competition="{escape(competition)}">보기</button>'
        )
        axis = str(row.get("change_axis") or "-")
        if trial_id in insight_trials and axis != "-":
            axis = f"insight: {axis}"
        if is_planned:
            axis = "-"
        insight_cell = trial_insight_trace(insight_by_trial.get(trial_id))
        plan = str(row.get("improvement_plan") or "-")
        source_trial_id = str(row.get("source_trial_id") or "-")
        submission_status = str((submission_by_trial.get(trial_id) or {}).get("status") or "")
        if submission_held:
            submit_cell = '<span class="badge muted">제출 보류</span>'
        elif submission_status == "duplicate_submission":
            duplicate_of = str((submission_by_trial.get(trial_id) or {}).get("duplicate_of_trial_id") or "이전 회차")
            submit_cell = (
                f'<span class="badge muted" title="{escape(duplicate_of)}와 동일한 제출 파일이라 Kaggle 제출을 생략했습니다.">'
                "중복 제출 생략</span>"
            )
        elif can_edit and not is_planned and row.get("lb_score") is None:
            submit_cell = (
                f'<button type="button" class="secondary" data-submit-trial'
                f' data-competition="{escape(competition)}" data-trial-id="{escape(trial_id)}">제출</button>'
            )
        else:
            submit_cell = "-"
        local_score = _compact_score(row.get("local_score"))
        submit_score = _compact_score(row.get("lb_score"))
        artifact_cell = trial_artifact_links(
            competition,
            trial_id,
            planned=is_planned,
            artifacts=user_artifacts_by_trial.get(trial_id, []),
        )
        body.append(
            '<tr data-trial-row>'
            f"<td>{escape(trial_id)}</td>"
            f"<td>{trial_status_badge(display_status)}</td>"
            f"<td>{insight_cell}</td>"
            f"<td>{escape(source_trial_id)}</td>"
            f"<td>{escape(local_score)}</td>"
            f"<td>{escape(submit_score)}</td>"
            f"<td>{_tooltip_cell(axis, 28)}</td>"
            f"<td>{_tooltip_cell(plan, 34)}</td>"
            f"<td>{best_badge(_best_label(row, personal=personal))}</td>"
            f"<td>{submit_cell}</td>"
            f"<td>{artifact_cell}</td>"
            f"<td>{detail_button}</td>"
            "</tr>"
        )
        mobile_cards.append(
            f'<article class="mobile-trial-card" data-mobile-trial-row="{escape(trial_id)}">'
            '<header><div>'
            f"<h3>{escape(trial_id)}</h3>{trial_status_badge(display_status)}"
            f"</div><span>기준 {escape(source_trial_id)}</span></header>"
            '<dl class="mobile-trial-scores">'
            f"<div><dt>local</dt><dd>{escape(local_score)}</dd></div>"
            f"<div><dt>submit</dt><dd>{escape(submit_score)}</dd></div>"
            '</dl>'
            '<details><summary>상세 결과와 산출물</summary>'
            '<dl class="mobile-trial-details">'
            f"<div><dt>개선축</dt><dd>{_tooltip_cell(axis, 64)}</dd></div>"
            f"<div><dt>인사이트</dt><dd>{insight_cell}</dd></div>"
            f"<div><dt>계획</dt><dd>{_tooltip_cell(plan, 96)}</dd></div>"
            f"<div><dt>베스트</dt><dd>{best_badge(_best_label(row, personal=personal))}</dd></div>"
            f"<div><dt>제출</dt><dd>{submit_cell}</dd></div>"
            f"<div><dt>산출물</dt><dd>{artifact_cell}</dd></div>"
            '</dl>'
            f"{detail_button}"
            '</details></article>'
        )
    return (
        '<div class="table-wrap trial-table-wrap"><table class="trial-table" data-page-size="5">'
        '<colgroup><col class="trial-col-id"><col class="trial-col-status"><col class="trial-col-insight"><col class="trial-col-source">'
        '<col class="trial-col-score"><col class="trial-col-score"><col class="trial-col-axis">'
        '<col class="trial-col-plan"><col class="trial-col-best"><col class="trial-col-submit">'
        '<col class="trial-col-artifacts"><col class="trial-col-detail"></colgroup>'
        "<thead><tr><th>trial</th><th>상태</th><th>인사이트</th><th>기준</th><th>local</th><th>submit</th><th>axis</th><th>plan</th><th>best</th><th>제출</th><th>산출물</th><th>상세</th></tr></thead>"
        f'<tbody>{("").join(body)}</tbody></table></div>'
        f'<section class="mobile-trial-list" aria-label="Trial 상세 목록">{"".join(mobile_cards)}</section>'
        '<nav class="pagination" aria-label="Trial 목록 페이지" data-trial-pagination></nav>'
    )


def _cached_trial_table_data(competition: str) -> dict[str, Any]:
    with _trial_table_cache_lock:
        cached = _trial_table_cache.get(competition)
        if cached is not None and time.monotonic() - cached[0] < _TRIAL_TABLE_CACHE_TTL_SECONDS:
            return deepcopy(cached[1])
    # All of these queries target the EFS-hosted SQLite file.  Cache the
    # assembled read model so a page render does not reopen it per component.
    data = {
        "rows": _sqlite_trial_rows(competition),
        "artifact_lines_by_trial": _sqlite_trial_artifact_lines_by_trial(competition),
        "user_artifacts_by_trial": _sqlite_user_artifacts_by_trial(competition),
        "insight_trials": user_insight_target_trial_ids(competition),
        "insight_by_trial": user_insight_trial_records(competition),
        "submission_by_trial": _submission_runs_by_trial(competition),
    }
    with _trial_table_cache_lock:
        _trial_table_cache[competition] = (time.monotonic(), deepcopy(data))
    return data


def _submission_runs_by_trial(competition: str) -> dict[str, dict[str, Any]]:
    """Read the small per-trial submission summaries for the cached table view."""
    root = project_root() / "experiments" / competition
    if not root.is_dir():
        return {}
    results: dict[str, dict[str, Any]] = {}
    for trial in root.iterdir():
        path = trial / "submission_run.json"
        if not trial.is_dir() or not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            results[trial.name] = value
    return results


def _tooltip_cell(value: str, limit: int) -> str:
    compact = _compact_cell(value, limit)
    if compact == value:
        return escape(value)
    return (
        f'<span class="cell-tooltip" title="{escape(value)}" '
        f'aria-label="{escape(value)}">{escape(compact)}</span>'
    )


def _trial_sort_value(row: dict[str, Any]) -> tuple[int, str]:
    trial_id = str(row.get("trial_id") or "")
    suffix = trial_id.rpartition("_")[2]
    return (int(suffix) if suffix.isdigit() else -1, trial_id)


def best_badge(label: str) -> str:
    if label == "-":
        return '<span class="badge muted">-</span>'
    return f'<span class="badge">{escape(label)}</span>'


def trial_insight_trace(record: dict[str, Any] | None) -> str:
    if not record:
        return "-"
    status = str(record.get("status") or "pending")
    label = {
        "pending": "대기",
        "planned": "예약",
        "applied": "반영 확인",
        "application_mismatch": "점검 필요",
        "evaluated": "평가 중",
        "completed": "완료",
        "exhausted": "검토 종료",
    }.get(status, status)
    source_trial = str(record.get("source_trial_id") or "-")
    axis = str(record.get("axis") or "")
    detail = f"{source_trial} 의견"
    if axis:
        detail += f" · {axis}"
    return (
        f'<span class="badge insight-status {escape(status)}" title="{escape(detail)}">{escape(label)}</span>'
        f'<span class="trial-insight-source">{escape(source_trial)}</span>'
    )


def trial_status_badge(status: str) -> str:
    value = status.casefold()
    label = {
        "discovered": "실행 전",
        "planned": "계획 완료",
        "ready": "계획 완료",
        "completed": "완료",
        "blocked": "중단",
        "recovery_pending": "로컬 완료 · 후처리 대기",
        "submission_failed": "제출 오류",
        "environment_preparation_required": "환경 준비 필요",
        "running": "진행 중",
    }.get(value, status or "-")
    tone = {
        "discovered": "planned",
        "planned": "planned",
        "ready": "planned",
        "recovery_pending": "recovery",
        "running": "running",
        "completed": "completed",
        "blocked": "blocked",
        "submission_failed": "blocked",
        "environment_preparation_required": "blocked",
    }.get(value, "muted")
    css = f"badge {tone}"
    return f'<span class="{css}">{escape(label)}</span>'


def _effective_trial_status(trial_id: str, status: str, snapshot: dict[str, Any]) -> str:
    loop = snapshot.get("loop") or {}
    loop_trial = str(loop.get("current_trial") or loop.get("next_trial") or "")
    if loop_trial != trial_id:
        return status
    loop_status = str(loop.get("status") or "").casefold()
    if loop_status in {"starting", "running", "resuming"}:
        return "running"
    if loop_status == "failed" and loop.get("error") == "recoverable_after_metrics_collection":
        return "recovery_pending"
    if loop_status=='failed' and loop.get('error')=='execution_environment_preparation_required':return 'environment_preparation_required'
    if loop_status == "failed" and str(loop.get("error") or "").startswith("submission_"):
        return "submission_failed"
    return status


def trial_artifact_links(
    competition: str,
    trial_id: str,
    *,
    planned: bool = False,
    artifacts: list[dict[str, Any]] | None = None,
) -> str:
    if planned:
        out_dir = project_root() / "experiments" / competition / trial_id
        plan_path = next(
            (
                path
                for path in [
                    out_dir / "user_view" / "01_plan.ko.md",
                    out_dir / "demo_experiment_plan.md",
                    out_dir / "next_experiment.md",
                ]
                if path.is_file()
            ),
            None,
        )
        plan_chip = (
            f'<button type="button" class="artifact-chip" data-open-artifact="{escape(project_relative_path(plan_path))}">계획</button>'
            if plan_path
            else '<span class="artifact-chip disabled">계획</span>'
        )
        return (
            f'{plan_chip} '
            '<span class="artifact-chip disabled">구조</span> '
            '<span class="artifact-chip disabled">점수</span>'
        )
    if artifacts is None:
        try:
            with state_db_connection(default_db_path()) as connection:
                rows = [
                    dict(row)
                    for row in connection.execute(
                        """
                        SELECT artifact_type, path
                        FROM trial_artifacts
                        WHERE competition_id = ?
                          AND trial_id = ?
                          AND is_user_facing = 1
                        ORDER BY artifact_type, path
                        """,
                        [competition, trial_id],
                    )
                ]
        except Exception:
            rows = []
    else:
        rows = artifacts
    if not rows:
        return '<span class="empty">-</span>'
    labels = {
        "plan_ko": "계획",
        "pipeline_structure_ko": "구조",
        "scores_ko": "점수",
    }
    links = [
        f'<button type="button" class="artifact-chip" data-open-artifact="{escape(project_relative_path(Path(str(row.get("path") or ""))))}">'
        f'{escape(labels.get(str(row.get("artifact_type") or ""), str(row.get("artifact_type") or "문서")))}</button>'
        for row in rows[:4]
        if row.get("path") and (artifacts is not None or _artifact_path_exists(Path(str(row["path"]))))
    ]
    return " ".join(links) if links else '<span class="empty">-</span>'


def _sqlite_user_artifacts_by_trial(competition: str) -> dict[str, list[dict[str, Any]]]:
    db_path = default_db_path()
    if not db_path.exists():
        return {}
    with state_db_connection(db_path) as connection:
        rows = [
            dict(row)
            for row in connection.execute(
                """
                SELECT trial_id, artifact_type, path
                FROM trial_artifacts
                WHERE competition_id = ? AND is_user_facing = 1
                ORDER BY trial_id, artifact_type, path
                """,
                [competition],
            )
        ]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("trial_id") or ""), []).append(row)
    return grouped


def _project_relative_or_none(path: Path, root: Path) -> Path | None:
    """Lexically contain path within root, without following symlinks.

    root's own subdirectories (experiments/, memory/, ...) are symlinks to
    persistent storage in the AWS deployment (see docker_entrypoint.sh), so
    Path.resolve() -- which follows symlinks -- walks straight past that
    boundary and resolves them to a path outside root even though they are
    the project's own data. os.path.normpath only collapses "." and ".."
    lexically, so it still blocks a path-traversal attempt while no longer
    mistaking the project's own symlinked storage for an escape.
    """
    normalized_root = os.path.normpath(str(root))
    normalized_path = os.path.normpath(str(path))
    try:
        return Path(normalized_path).relative_to(normalized_root)
    except ValueError:
        return None


def _allowed_real_roots(root: Path) -> list[Path]:
    """Every symlink boundary this project intentionally allows a request
    to cross: root itself, plus each of root's own immediate children
    (experiments/, memory/, ... -- the directories docker_entrypoint.sh
    symlinks to persistent storage). A symlink planted deeper inside one
    of those trees is not on this list, so it still gets rejected.
    """
    allowed = [Path(os.path.realpath(str(root)))]
    try:
        children = list(root.iterdir())
    except OSError:
        children = []
    allowed.extend(Path(os.path.realpath(str(child))) for child in children if child.is_dir())
    return allowed


def _is_safe_project_path(candidate: Path, root: Path) -> bool:
    """The actual access-control gate for serving a file: candidate must be
    lexically inside root (blocks "..") AND its real, symlink-resolved
    location must fall under one of root's known symlink boundaries (blocks
    an attacker-planted symlink from serving anything outside the project).
    """
    if _project_relative_or_none(candidate, root) is None:
        return False
    try:
        real_candidate = Path(os.path.realpath(str(candidate)))
    except OSError:
        return False
    return any(
        real_candidate == allowed_root or allowed_root in real_candidate.parents
        for allowed_root in _allowed_real_roots(root)
    )


def _artifact_path_exists(path: Path) -> bool:
    root = project_root()
    candidate = path if path.is_absolute() else root / path
    if not _is_safe_project_path(candidate, root):
        return False
    return candidate.is_file()


def artifact_panel(competition: str, snapshot: dict[str, Any]) -> str:
    locations = safe_artifact_locations(competition, snapshot)
    user_dir = locations.get("user_view")
    if not user_dir:
        return '<p class="empty">사용자용 산출물 위치를 확인하지 못했습니다.</p>'
    files = user_artifact_files(user_dir)
    if not files:
        return f'<p class="empty">아직 사용자용 산출물이 없습니다.</p><p class="path-text">{escape(user_dir)}</p>'
    items = [
        f'<li><button type="button" class="artifact-link" data-open-artifact="{escape(project_relative_path(path))}">{escape(artifact_title(path))}</button><span>{escape(path.name)}</span></li>'
        for path in files
    ]
    return f'<ul class="artifact-list">{"".join(items)}</ul><p class="path-text">{escape(user_dir)}</p>'


def safe_artifact_locations(competition: str, snapshot: dict[str, Any]) -> dict[str, Path]:
    try:
        return _artifact_locations(competition, snapshot)
    except Exception:
        return {}


def user_artifact_files(user_dir: Path) -> list[Path]:
    if not user_dir.exists() or not user_dir.is_dir():
        return []
    preferred = [
        "01_plan.ko.md",
        "02_pipeline_structure.ko.md",
        "03_scores.ko.md",
        "README.ko.md",
    ]
    found = {path.name: path for path in user_dir.iterdir() if path.is_file()}
    ordered = [found[name] for name in preferred if name in found]
    extras = sorted(
        [
            path
            for name, path in found.items()
            if name not in preferred and path.suffix.lower() in {".md", ".txt", ".csv"}
        ],
        key=lambda item: item.name,
    )
    return ordered + extras


def artifact_title(path: Path) -> str:
    labels = {
        "01_plan.ko.md": "실험 계획서",
        "02_pipeline_structure.ko.md": "파이프라인 구조도",
        "03_scores.ko.md": "로컬 / 제출 점수",
        "README.ko.md": "사용자 안내",
    }
    return labels.get(path.name, path.stem)


def artifact_href(path: Path) -> str:
    return "/artifact?" + urlencode({"path": project_relative_path(path)})


def project_relative_path(path: Path) -> str:
    relative = _project_relative_or_none(path, project_root())
    if relative is None:
        return str(path)
    return str(relative).replace("\\", "/")


def locations_panel(competition: str, snapshot: dict[str, Any]) -> str:
    labels = {
        "user_view": "사용자용 산출물 폴더",
        "workspace": "작업 코드 폴더",
        "experiment_root": "실험 전체 기록 폴더",
        "internal": "현재 trial 내부 기록 폴더",
        "submission": "제출 파일 폴더",
    }
    locations = safe_artifact_locations(competition, snapshot)
    rows = [
        f"<li><strong>{escape(labels[key])}</strong><br><code>{escape(path)}</code></li>"
        for key, path in locations.items()
        if key in labels
    ]
    rows.append(f"<li><strong>SQLite DB</strong><br><code>{escape(default_db_path())}</code></li>")
    return f'<ul class="location-list">{"".join(rows)}</ul>'


def load_artifact_content(relative_path: str) -> dict[str, Any]:
    path = resolve_project_file(relative_path)
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(str(exc)) from exc
    return {
        "title": artifact_title(path),
        "path": project_relative_path(path),
        "content": content,
    }


def render_settings(status: dict[str, bool], *, saved: bool, first_run: bool) -> str:
    notice_html = ""
    if saved:
        notice_html = '<p class="notice">저장했습니다.</p>'
    elif first_run:
        notice_html = (
            "<p class=\"notice\">처음 실행하시는군요. 사용할 API 키를 입력해주세요. "
            "키가 없어도 \"저장하고 시작하기\"를 눌러 로컬 근거 모드로 바로 시작할 수 있습니다.</p>"
        )
    rows = []
    for field_name, _, label, input_type in CREDENTIAL_FIELDS:
        state = "설정됨 (변경하려면 새 값을 입력하세요)" if status.get(field_name) else "미설정"
        rows.append(
            f"""<p>
  <label>{escape(label)} <small>({state})</small><br>
  <input type="{input_type}" name="{field_name}" autocomplete="off">
  </label>
</p>"""
        )
    is_aws = aws_deployment_mode()
    storage_note = (
        "운영자 전용 설정입니다. 입력한 키는 AWS 운영 저장소에 보관되며, "
        "서비스의 공용 실험 계정으로 사용됩니다. 키 값은 화면에 다시 표시되지 않습니다."
        if is_aws
        else "여기서 입력한 키는 이 컴퓨터에만 저장되며, 어디로도 전송되지 않습니다."
    )
    back_link = "" if first_run else '<p><a href="/">대시보드로 돌아가기</a></p>'
    return page(
        title="API 키 설정",
        body=f"""
    <main class="dashboard-shell narrow">
      <header class="app-header">
        <div>
          <p class="eyebrow">Research Agent</p>
          <h1>API 키 설정</h1>
          <p class="subtitle">{storage_note}</p>
        </div>
      </header>
      {notice_html}
      <form method="post" action="/settings">
      {"".join(rows)}
      <button type="submit">저장</button>
      </form>
      {back_link}
    </main>
""",
    )


def render_artifact_page(relative_path: str) -> str:
    path = resolve_project_file(relative_path)
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(str(exc)) from exc
    return page(
        title=path.name,
        body=f"""
    <main class="dashboard-shell narrow">
      <header class="app-header">
        <div>
          <p class="eyebrow">사용자용 산출물</p>
          <h1>{escape(artifact_title(path))}</h1>
          <p class="subtitle">{escape(project_relative_path(path))}</p>
        </div>
        <nav><a href="/">대시보드로 돌아가기</a></nav>
      </header>
      <article class="panel wide">
        <pre class="document-view">{escape(content)}</pre>
      </article>
    </main>
""",
    )


def render_completed_example() -> str:
    example_dir = Path(__file__).with_name("assets") / "examples" / "titanic"
    sections = []
    for filename, label in (
        ("01_plan.ko.md", "실험 계획"),
        ("02_pipeline_structure.ko.md", "파이프라인 구조"),
        ("03_scores.ko.md", "점수 기록"),
    ):
        content = (example_dir / filename).read_text(encoding="utf-8")
        sections.append(
            f'<details class="panel"><summary>{label}</summary>'
            f'<pre class="document-view">{escape(content)}</pre></details>'
        )
    return page(
        title="완료된 실험 예제",
        body=f"""
        <main class="dashboard-shell narrow">
          <header class="app-header">
            <div>
              <p class="eyebrow">완료된 실험 예제</p>
              <h1>Titanic 생존 예측</h1>
              <p class="subtitle">기존 실험의 첫 회차인 trial_001을 열어보고 점수와 산출물을 확인하세요.</p>
            </div>
            <nav><a href="/experiments">실험 목록으로</a></nav>
          </header>
          <section class="summary-grid" aria-label="예제 실험 결과">
            {metric_card("상태", "완료", tone="completed")}
            {metric_card("모델", "로지스틱 회귀")}
            {metric_card("검증 정확도", "80.45%")}
          </section>
          <p>검증 데이터 179건 중 144건의 생존 여부를 맞혔습니다. 이 점수는 검증 데이터에 대한 정확도입니다.</p>
          <section class="stack" aria-label="예제 산출물">{''.join(sections)}</section>
        </main>
        """,
    )


def render_titanic_walkthrough() -> str:
    path = Path(__file__).with_name("assets") / "examples" / "titanic" / "walkthrough.html"
    return page(
        title="Titanic 예제 따라 하기",
        body='<main class="dashboard-shell narrow">'
        '<nav><a href="/experiments">← 실험 목록으로</a></nav>'
        + path.read_text(encoding="utf-8")
        + "</main>",
    )


def resolve_project_file(relative_path: str) -> Path:
    if not relative_path:
        raise ValueError("empty path")
    root = project_root()
    requested = Path(relative_path.replace("\\", "/"))
    candidate = requested if requested.is_absolute() else (root / requested)
    if not _is_safe_project_path(candidate, root):
        raise ValueError("path escapes project root")
    if not candidate.is_file():
        raise FileNotFoundError(str(candidate))
    return candidate


def page(*, title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <script>
    (() => {{
      try {{
        document.documentElement.dataset.theme = localStorage.getItem("research-agent-theme") || "light";
      }} catch (error) {{
        document.documentElement.dataset.theme = "light";
      }}
    }})();
  </script>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #16202a;
      --muted: #617084;
      --line: #d9e0e7;
      --soft: #eef2f5;
      --accent: #0f766e;
      --accent-2: #40566f;
      --danger: #b13f3f;
      --terminal-bg: #151a1f;
      --terminal-fg: #edf2f7;
    }}
    html[data-theme="dark"] {{
      --bg: #09111f;
      --panel: #101c2d;
      --ink: #e9f1fb;
      --muted: #9aabc2;
      --line: #273b56;
      --soft: #17263a;
      --accent: #35d5c2;
      --accent-2: #b4c6dc;
      --danger: #ef7777;
      --terminal-bg: #070d16;
      --terminal-fg: #e9f1fb;
    }}
    * {{ box-sizing: border-box; }}
    [hidden] {{ display: none !important; }}
    body {{ margin: 0; font-family: Arial, "Malgun Gothic", sans-serif; background: var(--bg); color: var(--ink); }}
    a {{ color: var(--accent); text-decoration: none; }}
    .dashboard-shell {{ max-width: 1240px; margin: 0 auto; padding: 24px; }}
    .experiment-dashboard {{ padding-bottom: 120px; scroll-padding-bottom: 120px; }}
    .dashboard-shell.narrow {{ max-width: 920px; }}
    .app-header {{ display: flex; justify-content: space-between; gap: 18px; align-items: flex-start; margin-bottom: 18px; }}
    .app-header > div {{ min-width: 0; }}
    .eyebrow {{ margin: 0 0 4px; color: var(--accent); font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0; }}
    h1 {{ margin: 0; font-size: 28px; line-height: 1.2; }}
    h2 {{ margin: 0 0 8px; font-size: 18px; }}
    h3 {{ margin: 0 0 8px; font-size: 15px; }}
    .subtitle, .panel-head p {{ margin: 6px 0 0; color: var(--muted); line-height: 1.45; }}
    .competition-page-link {{ display: inline-flex; align-items: center; gap: 6px; margin-top: 10px; max-width: 100%; font-size: 13px; font-weight: 600; line-height: 1.5; }}
    .competition-page-link:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 3px; }}
    nav {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    nav a, .mini-link {{ border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; color: var(--accent-2); background: var(--panel); font-size: 13px; }}
    .dashboard-actions {{ justify-content: flex-end; }}
    .dashboard-desktop-utilities {{ display: contents; }}
    .dashboard-mobile-utilities {{ display: none; position: relative; }}
    .dashboard-mobile-utilities summary {{ list-style: none; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; background: var(--panel); color: var(--accent-2); font-size: 13px; font-weight: 700; cursor: pointer; }}
    .dashboard-mobile-utilities summary::-webkit-details-marker {{ display: none; }}
    .dashboard-mobile-utilities > div {{ position: absolute; right: 0; top: calc(100% + 8px); z-index: 35; display: grid; gap: 6px; min-width: 116px; padding: 8px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); box-shadow: 0 12px 28px rgba(22,32,42,.2); }}
    .dashboard-mobile-utilities > div a {{ white-space: nowrap; }}
    .tutorial-entry-links, .dashboard-tutorial-heading {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; min-width: 0; }}
    .tutorial-entry-links {{ margin-top: 12px; }}
    .tutorial-help-link, .tutorial-example-link {{ display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 44px; max-width: 100%; padding: 7px 12px; border: 1px solid var(--line); border-radius: 7px; background: var(--panel); color: var(--ink); font-size: 14px; font-weight: 700; }}
    .tutorial-example-link {{ border-color: var(--accent); background: var(--accent); color: #fff; }}
    html[data-theme="dark"] .tutorial-example-link {{ color: var(--bg); }}
    .tutorial-help-icon {{ display: inline-grid; place-items: center; width: 18px; height: 18px; flex: 0 0 18px; border: 1px solid currentColor; border-radius: 50%; font-size: 12px; line-height: 1; }}
    .tutorial-help-link:hover {{ border-color: var(--accent); color: var(--accent); }}
    .tutorial-example-link:hover {{ text-decoration: underline; }}
    :is(.tutorial-help-link, .tutorial-example-link):focus-visible {{ outline: 2px solid var(--accent); outline-offset: 3px; }}
    .theme-toggle {{ position: relative; width: 66px; height: 34px; flex: 0 0 auto; padding: 0; border: 1px solid var(--line); border-radius: 999px; background: var(--soft); cursor: pointer; transition: background .24s ease, border-color .2s ease, transform .15s ease; }}
    .theme-toggle:hover {{ border-color: var(--accent); }}
    .theme-toggle:active {{ transform: scale(.96); }}
    .theme-toggle:focus-visible {{ border-color: var(--accent); outline: 3px solid color-mix(in srgb, var(--accent) 30%, transparent); outline-offset: 3px; }}
    .theme-toggle-icon {{ position: absolute; top: 6px; z-index: 1; width: 20px; height: 20px; display: grid; place-items: center; font-size: 15px; line-height: 1; transition: color .2s ease, opacity .2s ease; }}
    .theme-toggle-sun {{ left: 6px; color: #c47d08; }}
    .theme-toggle-moon {{ right: 6px; color: var(--muted); opacity: .56; }}
    .theme-toggle-thumb {{ position: absolute; top: 3px; left: 3px; z-index: 2; width: 26px; height: 26px; border-radius: 50%; background: var(--panel); box-shadow: 0 2px 6px rgba(20, 39, 30, .22); transform: translateX(0); transition: transform .28s cubic-bezier(.25, 1.25, .45, 1), background .24s ease; }}
    html[data-theme="dark"] .theme-toggle {{ background: #147b71; border-color: #147b71; }}
    html[data-theme="dark"] .theme-toggle-sun {{ color: var(--muted); opacity: .5; }}
    html[data-theme="dark"] .theme-toggle-moon {{ color: #d8fff5; opacity: 1; }}
    html[data-theme="dark"] .theme-toggle-thumb {{ background: #e9fff8; transform: translateX(32px); }}
    .user-chip {{ display: inline-flex; align-items: center; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; background: var(--soft); color: var(--ink); font-size: 13px; font-weight: 700; }}
    .logout-form {{ margin: 0; }}
    .logout-form button {{ border: 1px solid var(--line); background: var(--panel); color: var(--accent-2); }}
    .dashboard-actions button {{ padding: 8px 11px; }}
    .header-experiment-switch {{ display: grid; grid-template-columns: auto minmax(240px, 390px) auto; gap: 8px; align-items: center; margin-top: 12px; }}
    .header-experiment-switch label {{ font-size: 13px; }}
    .header-experiment-switch select {{ min-width: 0; }}
    .header-experiment-switch button {{ padding: 9px 12px; }}
    .notice {{ margin-bottom: 14px; border: 1px solid #b7dccf; background: #e9f7f2; color: #0d594e; border-radius: 8px; padding: 12px 14px; line-height: 1.65; }}
    .notice-title {{ display: block; margin-bottom: 6px; }}
    .notice-body {{ white-space: pre-wrap; }}
    .execution-summary-cards {{ display: contents; }}
    .start-request-notice.local-execution-notice {{ position: fixed; right: 20px; bottom: 20px; z-index: 12; margin: 0; max-width: min(440px, calc(100vw - 40px)); white-space: pre-line; pointer-events: none; }}
    .start-request-notice {{ margin-bottom: 14px; border: 1px solid #9ecfd1; background: #e7f8f7; color: #0d625f; border-radius: 8px; padding: 12px 14px; line-height: 1.55; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }}
    .metric {{ border: 1px solid var(--line); background: var(--panel); border-radius: 8px; padding: 14px; min-height: 88px; }}
    .metric .label {{ color: var(--muted); font-size: 13px; margin-bottom: 8px; }}
    .metric .value {{ font-size: 18px; font-weight: 700; line-height: 1.35; overflow-wrap: anywhere; }}
    .metric .value span {{ display: inline-block; margin-top: 3px; color: var(--muted); font-size: 13px; font-weight: 500; }}
    .dashboard-design-v2 .summary-grid {{ grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
    .dashboard-design-v2 .metric {{ min-height: 98px; padding: 15px; border-color: color-mix(in srgb, var(--line) 86%, var(--accent)); }}
    .dashboard-design-v2 .metric:nth-child(2) {{ grid-column: span 2; border-color: color-mix(in srgb, var(--accent) 72%, var(--line)); background: color-mix(in srgb, var(--soft) 72%, var(--accent)); }}
    .dashboard-design-v2 .metric:nth-child(2) .label::before {{ content: "다음 실행 · "; color: var(--accent); font-weight: 700; }}
    .dashboard-design-v2 .metric:nth-child(2) .value {{ font-size: 22px; }}
    .dashboard-design-v2 .metric.ready {{ border-left: 4px solid #cc8a18; }}
    .dashboard-design-v2 .metric.running {{ border-left: 4px solid #16806a; }}
    .dashboard-design-v2 .metric.completed {{ border-left: 4px solid #2c9a69; }}
    .dashboard-design-v2 .metric.blocked {{ border-left: 4px solid #bd4a45; }}
    .progress-panel, .panel {{ min-width: 0; border: 1px solid var(--line); background: var(--panel); border-radius: 8px; padding: 16px; }}
    .progress-panel {{ margin-bottom: 14px; }}
    .progress-panel pre {{ margin: 0; border-radius: 6px; background: var(--soft); padding: 12px; color: var(--ink); white-space: pre-wrap; line-height: 1.55; }}
    .execution-progress-panel .hint {{ color: var(--muted); font-size: 13px; margin: 4px 0 10px; }}
    .execution-progress-attempt {{ margin: 0 0 10px; }}
    .execution-progress-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    .execution-progress-table th, .execution-progress-table td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    .execution-progress-table th {{ color: var(--muted); font-weight: 600; }}
    .execution-stage-badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .execution-stage-planned {{ background: var(--soft); color: var(--muted); }}
    .execution-stage-started {{ background: #fff3d6; color: #8a5a00; }}
    .execution-stage-completed {{ background: #e3f6ec; color: #166a44; }}
    .execution-stage-failed {{ background: #fde3e1; color: #a0312b; }}
    .execution-stage-skipped {{ background: var(--soft); color: var(--muted); }}
    .execution-progress-training {{ margin: 10px 0 0; font-size: 13px; color: var(--muted); }}
    .execution-progress-technical-log {{ margin-top: 10px; }}
    .execution-progress-technical-log summary {{ cursor: pointer; color: var(--muted); font-size: 13px; }}
    .execution-progress-technical-log pre {{ margin: 6px 0 10px; border-radius: 6px; background: var(--soft); padding: 10px; font-size: 12px; white-space: pre-wrap; max-height: 220px; overflow: auto; }}
    .class-comparison-panel .panel-head {{ align-items: center; flex-wrap: wrap; }}
    .model-compute-controls {{ display:flex; align-items:center; flex-wrap:wrap; gap:18px; margin:12px 0; }}
    .model-compute-controls label {{ display:flex; align-items:center; gap:8px; }}
    .model-compute-controls input[type=checkbox] {{ width:auto; }}
    .model-compute-panel [hidden] {{ display:none !important; }}
    .class-comparison-select-label {{ font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 8px; }}
    .class-comparison-select-label select {{ font: inherit; padding: 4px 8px; border-radius: 6px; border: 1px solid var(--line); background: var(--panel); color: var(--ink); }}
    .class-comparison-baseline-note {{ font-size: 13px; color: var(--muted); margin: 0 0 10px; }}
    .class-comparison-name-note {{ font-size: 12px; color: var(--muted); margin: 0 0 10px; font-style: italic; }}
    .class-comparison-table {{ width: 100%; border-collapse: collapse; font-size: 14px; margin-bottom: 10px; }}
    .class-comparison-table th, .class-comparison-table td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }}
    .class-comparison-table th {{ color: var(--muted); font-weight: 600; }}
    .class-delta-up {{ color: #166a44; font-weight: 600; }}
    .class-delta-down {{ color: #a0312b; font-weight: 600; }}
    .class-delta-flat {{ color: var(--muted); }}
    .class-delta-unknown {{ color: var(--muted); }}
    .class-confusion-matrix {{ margin-top: 8px; }}
    .class-confusion-matrix summary {{ cursor: pointer; color: var(--muted); font-size: 13px; }}
    .class-confusion-matrix table {{ margin-top: 8px; border-collapse: collapse; font-size: 13px; }}
    .class-confusion-matrix th, .class-confusion-matrix td {{ padding: 6px 10px; border: 1px solid var(--line); text-align: center; }}
    .class-confusion-matrix th {{ color: var(--muted); font-weight: 600; }}
    .model-compute-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    .model-compute-table th, .model-compute-table td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }}
    .model-compute-table th {{ color: var(--muted); font-weight: 600; }}
    .model-compute-panel .hint {{ color: var(--muted); font-size: 13px; margin: 4px 0 10px; }}
    .model-compute-row-failed {{ color: var(--muted); }}
    .model-compute-row-failed td:last-child {{ font-style: italic; }}
    .dashboard-content {{ min-width: 0; display: grid; gap: 14px; }}
    .panel.wide {{ grid-column: 1 / -1; }}
    .panel-head {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 12px; }}
    .table-wrap {{ width: 100%; max-width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    .trial-table {{ min-width: 1400px; table-layout: fixed; }}
    .trial-col-id {{ width: 106px; }}
    .trial-col-status {{ width: 110px; }}
    .trial-col-insight {{ width: 122px; }}
    .trial-col-source {{ width: 105px; }}
    .trial-col-score {{ width: 82px; }}
    .trial-col-axis {{ width: 190px; }}
    .trial-col-plan {{ width: 310px; }}
    .trial-col-best {{ width: 66px; }}
    .trial-col-submit {{ width: 70px; }}
    .trial-col-artifacts {{ width: 172px; }}
    .trial-col-detail {{ width: 64px; }}
    .trial-table td:nth-child(2), .trial-table td:nth-child(10), .trial-table td:nth-child(11), .trial-table td:nth-child(11) summary {{ white-space: nowrap; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 10px 8px; text-align: left; vertical-align: top; font-size: 14px; }}
    th {{ color: var(--muted); font-size: 13px; background: #fafbfc; }}
    td details pre {{ margin: 8px 0 0; min-width: 260px; white-space: pre-wrap; }}
    .mobile-trial-list {{ display: none; }}
    .mobile-trial-card {{ border: 1px solid var(--line); border-radius: 8px; background: var(--panel); padding: 14px; }}
    .mobile-trial-card header {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }}
    .mobile-trial-card header > div {{ display: flex; align-items: center; gap: 8px; min-width: 0; }}
    .mobile-trial-card h3 {{ margin: 0; font-size: 16px; }}
    .mobile-trial-card header > span {{ color: var(--muted); font-size: 12px; white-space: nowrap; }}
    .mobile-trial-scores, .mobile-trial-details {{ margin: 12px 0 0; }}
    .mobile-trial-scores {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .mobile-trial-scores div {{ border-radius: 6px; padding: 9px 10px; background: var(--soft); }}
    .mobile-trial-scores dt, .mobile-trial-details dt {{ color: var(--muted); font-size: 11px; }}
    .mobile-trial-scores dd, .mobile-trial-details dd {{ margin: 4px 0 0; font-weight: 700; }}
    .mobile-trial-card details {{ margin-top: 12px; }}
    .mobile-trial-card summary {{ color: var(--accent-2); cursor: pointer; font-weight: 700; }}
    .mobile-trial-details {{ display: grid; gap: 10px; }}
    .mobile-trial-details div {{ border-top: 1px solid var(--line); padding-top: 10px; }}
    .mobile-trial-card pre {{ margin: 12px 0 0; padding: 10px; border-radius: 6px; background: var(--soft); color: var(--ink); white-space: pre-wrap; overflow-x: auto; }}
    .cell-tooltip {{ cursor: help; text-decoration: underline dotted #9aa7b3; text-underline-offset: 3px; }}
    .badge {{ display: inline-block; border-radius: 999px; background: #dff2eb; color: #0d594e; padding: 3px 8px; font-size: 12px; font-weight: 700; }}
    .badge.planned {{ background: #e8eef5; color: #3f5871; }}
    .badge.muted {{ background: var(--soft); color: var(--muted); }}
    .badge.insight-status {{ background: #e5ecff; color: #35579c; }}
    .badge.insight-status.applied, .badge.insight-status.completed {{ background: #ddf3e5; color: #17633f; }}
    .badge.insight-status.application_mismatch {{ background: #f8e2e1; color: #a43632; }}
    .trial-insight-source {{ display: block; margin-top: 4px; color: var(--muted); font-size: 11px; white-space: nowrap; }}
    .dashboard-design-v2 .badge.planned {{ background: #fff0d4; color: #95610a; }}
    .dashboard-design-v2 .badge.running {{ background: #d9f3ed; color: #126a58; }}
    .dashboard-design-v2 .badge.completed {{ background: #ddf3e5; color: #17633f; }}
    .dashboard-design-v2 .badge.recovery {{ background: #e9eef3; color: #4e6070; }}
    .dashboard-design-v2 .badge.blocked {{ background: #f8e2e1; color: #a43632; }}
    html[data-theme="dark"] .dashboard-design-v2 .metric:nth-child(2) {{ border-color: #257d77; background: #102d35; }}
    html[data-theme="dark"] .dashboard-design-v2 .badge.planned {{ background: #49391a; color: #f2cd78; }}
    html[data-theme="dark"] .dashboard-design-v2 .badge.running {{ background: #153e42; color: #75f1df; }}
    html[data-theme="dark"] .dashboard-design-v2 .badge.completed {{ background: #173d2e; color: #8ee6ae; }}
    html[data-theme="dark"] .dashboard-design-v2 .badge.recovery {{ background: #293d56; color: #c9d9ec; }}
    html[data-theme="dark"] .dashboard-design-v2 .badge.blocked {{ background: #4c2731; color: #ffb5b5; }}
    html[data-theme="dark"] .badge.insight-status {{ background: #293a62; color: #b9cdfc; }}
    html[data-theme="dark"] .badge.insight-status.applied, html[data-theme="dark"] .badge.insight-status.completed {{ background: #173d2e; color: #8ee6ae; }}
    html[data-theme="dark"] .badge.insight-status.application_mismatch {{ background: #4c2731; color: #ffb5b5; }}
    .artifact-chip {{ display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: 3px 8px; margin: 0 4px 4px 0; font: inherit; font-size: 12px; background: #fff; color: var(--ink); cursor: pointer; }}
    .artifact-chip.disabled {{ background: var(--soft); color: #9aa4ae; cursor: not-allowed; opacity: .72; }}
    .artifact-list, .location-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
    .artifact-list li {{ border: 1px solid var(--line); border-radius: 6px; padding: 10px; display: grid; gap: 3px; }}
    .artifact-list span, .path-text, .empty, .hint {{ color: var(--muted); }}
    .artifact-link {{ border: none; background: none; padding: 0; margin: 0; font: inherit; color: var(--accent-2); text-decoration: underline; cursor: pointer; text-align: left; }}
    .path-text {{ margin: 12px 0 0; font-size: 12px; overflow-wrap: anywhere; }}
    .location-list li {{ padding: 8px 0; border-bottom: 1px solid var(--line); }}
    .analysis-box {{ border: 1px solid var(--line); border-radius: 8px; background: #fafbfc; padding: 12px; }}
    .analysis-box ul {{ margin-top: 8px; }}
    code {{ color: var(--accent-2); overflow-wrap: anywhere; }}
    label, summary {{ color: var(--ink); font-weight: 700; }}
    summary {{ cursor: pointer; }}
    .stack {{ display: grid; gap: 9px; }}
    .divided {{ margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--line); }}
    .button-row {{ margin-top: 10px; }}
    .inline-control {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }}
    .inline-control.compact {{ grid-template-columns: 110px auto; justify-content: start; }}
    .trial-count-control {{ display: flex; align-items: stretch; gap: 0; width: 100%; height: 44px; border: 1px solid var(--line); border-radius: 5px; overflow: hidden; }}
    .trial-count-steps {{ display: flex; flex-direction: column; gap: 0; flex: 0 0 34px; border-left: 1px solid var(--line); }}
    .trial-count-control .trial-count-step {{ width: 34px; height: 21px; min-height: 0; flex: 1; padding: 0; border: 0; border-radius: 0; font-size: 10px; line-height: 1; touch-action: manipulation; }}
    .trial-count-control .trial-count-step + .trial-count-step {{ border-top: 1px solid var(--line); }}
    .trial-count-control input {{ flex: 1 1 0; min-width: 0; width: 0; height: 42px; border: 0; border-radius: 0; box-sizing: border-box; text-align: left; padding: 0 14px; font-size: 17px; appearance: textfield; -moz-appearance: textfield; }}
    .trial-count-control input::-webkit-inner-spin-button, .trial-count-control input::-webkit-outer-spin-button {{ -webkit-appearance: none; margin: 0; }}
    .trial-count-control .trial-count-step:disabled {{ opacity: .4; cursor: not-allowed; }}
    .trial-count-control .trial-count-step:focus-visible {{ outline: 3px solid #148a75; outline-offset: 2px; }}
    .trial-count-control:focus-within {{ outline: 2px solid #a9d9cd; outline-offset: 2px; }}
    .modal.experiment-control-dialog {{ width: min(760px, 100%); padding: 0; }}
    .experiment-control-dialog .modal-head {{ padding: 22px 24px; margin: 0; border-bottom: 1px solid var(--line); }}
    .experiment-control-dialog .modal-head h2 {{ font-size: 21px; }}
    .control-split {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }}
    .control-run-settings, .control-history {{ padding: 24px; min-width: 0; }}
    .control-history {{ background: var(--panel-soft, #f7f9fa); border-left: 1px solid var(--line); }}
    .control-history h3, .control-next-run h3 {{ font-size: 13px; margin: 0 0 16px; }}
    .control-history-trial {{ color: var(--muted); font-size: 12px; margin: -8px 0 14px; }}
    .control-empty, .control-history-note {{ font-size: 12px; color: var(--muted); line-height: 1.7; }}
    .control-usage-table {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 12px; }}
    .control-usage-table th, .control-usage-table td {{ padding: 10px 4px; border-bottom: 1px solid var(--line); vertical-align: top; text-align: right; overflow-wrap: anywhere; }}
    .control-usage-table th {{ color: var(--muted); font-weight: 400; }}
    .control-usage-table th:first-child, .control-usage-table td:first-child {{ width: 46%; text-align: left; padding-left: 0; }}
    .control-usage-table small {{ display: block; margin-top: 4px; color: var(--muted); font-size: 10px; }}
    .control-usage-total {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; padding-top: 18px; font-size: 12px; color: var(--muted); }}
    .control-usage-total strong {{ color: var(--ink); font-size: 16px; overflow-wrap: anywhere; }}
    .control-next-run {{ margin-top: 24px; padding-top: 20px; border-top: 1px solid var(--line); }}
    .control-next-run dl {{ margin: 0; font-size: 12px; }}
    .control-next-run dl > div {{ display: flex; justify-content: space-between; gap: 16px; padding: 12px 0; border-bottom: 1px solid var(--line); }}
    .control-next-run dt {{ color: var(--muted); }}
    .control-next-run dd {{ margin: 0; text-align: right; overflow-wrap: anywhere; }}
    .experiment-control-dialog .control-actions {{ margin: 0; padding: 18px 24px; border-top: 1px solid var(--line); }}
    @media (max-width: 620px) {{
      .control-split {{ grid-template-columns: minmax(0, 1fr); }}
      .control-history {{ border-left: 0; border-top: 1px solid var(--line); }}
      .control-run-settings, .control-history {{ padding: 20px; }}
    }}
    .control-actions {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
    .control-actions form {{ margin: 0; }}
    .two {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; align-items: start; }}
    .field {{ display: grid; gap: 4px; }}
    .field label {{ font-size: 12px; font-weight: 600; color: var(--muted); }}
    .new-experiment-schema-help {{ margin: -3px 0 2px; font-size: 12px; }}
    .upload-drop-zone {{ display: grid; place-items: center; text-align: center; border: 2px dashed var(--line); border-radius: 8px; padding: 36px 16px; margin: 12px 0; cursor: pointer; color: var(--muted); transition: border-color .15s, background .15s; }}
    .upload-drop-zone.dragover {{ border-color: var(--accent); background: var(--soft); color: var(--ink); }}
    .upload-file-list {{ list-style: none; margin: 0 0 8px; padding: 0; display: grid; gap: 6px; }}
    .upload-file-list li {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font-size: 13px; }}
    .upload-file-list button {{ width: auto; padding: 2px 8px; background: transparent; color: var(--muted); border: none; cursor: pointer; }}
    input, select, textarea {{ width: 100%; border: 1px solid var(--line); border-radius: 6px; padding: 10px; font: 14px Arial, "Malgun Gothic", sans-serif; color: var(--ink); background: #fff; }}
    input:disabled {{ border-color: #d7dce2; background: #e8ebef; color: #8a949f; cursor: not-allowed; }}
    textarea {{ min-height: 92px; resize: vertical; }}
    button {{ border: 0; border-radius: 6px; background: var(--accent); color: #fff; padding: 10px 13px; font-weight: 700; cursor: pointer; white-space: nowrap; }}
    button.secondary {{ background: var(--accent-2); }}
    button.danger {{ background: var(--danger); }}
    .icon-button {{ width: 36px; height: 36px; padding: 0; border-radius: 50%; background: var(--soft); color: var(--ink); font-size: 22px; font-weight: 400; }}
    .check {{ display: flex; align-items: center; gap: 8px; color: var(--muted); font-weight: 500; }}
    .check input {{ width: auto; }}
    .hint {{ margin: 0 0 10px; white-space: pre-wrap; line-height: 1.55; }}
    .registration-note {{ margin: 0 0 16px; padding: 11px 12px; border-left: 3px solid var(--accent); background: var(--soft); color: var(--muted); line-height: 1.5; }}
    .pagination {{ justify-content: center; margin-top: 14px; }}
    .pagination button {{ min-width: 36px; height: 36px; padding: 0; border: 1px solid var(--line); background: #fff; color: var(--accent-2); }}
    .pagination button[aria-current="page"] {{ border-color: var(--accent); background: var(--accent); color: #fff; }}
    .modal-backdrop {{ position: fixed; inset: 0; z-index: 60; display: grid; place-items: center; padding: 20px; background: rgba(22,32,42,.46); }}
    .modal {{ width: min(560px, 100%); max-height: calc(100vh - 40px); overflow-y: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); padding: 20px; box-shadow: 0 24px 70px rgba(22,32,42,.3); }}
    .modal.modal-large {{ width: min(780px, 100%); }}
    .modal-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 16px; }}
    .modal.trial-detail-dialog {{ width: min(1000px, 100%); height: min(760px, calc(100dvh - 40px)); display: flex; flex-direction: column; overflow: hidden; padding: 0; }}
    .trial-detail-dialog .modal-head {{ flex: none; padding: 18px 24px; margin: 0; border-bottom: 1px solid var(--line); align-items: center; }}
    .trial-detail-dialog .modal-head h2 {{ font-size: 18px; margin: 0; }}
    #trial-detail-body {{ flex: 1; min-height: 0; overflow: auto; padding: 0 24px 20px; }}
    .trial-detail-overview {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 0; padding: 20px 0; font-variant-numeric: tabular-nums; }}
    .trial-detail-overview dt {{ color: var(--muted); font-size: 12px; }}
    .trial-detail-overview dd {{ margin: 6px 0 0; display: grid; gap: 5px; overflow-wrap: anywhere; }}
    .trial-detail-overview dd strong {{ font-size: 20px; font-weight: 600; }}
    .trial-detail-overview small {{ color: var(--muted); font-size: 11px; line-height: 1.5; }}
    .trial-detail-tabs {{ display: flex; gap: 20px; border-bottom: 1px solid var(--line); margin-bottom: 4px; }}
    .trial-detail-tabs button {{ background: transparent; color: var(--muted); border-radius: 0; padding: 12px 0; border-bottom: 2px solid transparent; }}
    .trial-detail-tabs button[aria-selected="true"] {{ color: var(--accent); border-color: var(--accent); }}
    .trial-detail-section {{ padding: 18px 0; border-bottom: 1px solid var(--line); }}
    .trial-detail-section:last-child {{ border-bottom: 0; }}
    .trial-detail-section h3 {{ margin: 0 0 14px; font-size: 15px; }}
    .trial-detail-section h4 {{ margin: 18px 0 10px; font-size: 14px; }}
    .trial-detail-fields {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px 20px; margin: 0 0 12px; }}
    .trial-detail-fields dt {{ font-size: 12px; color: var(--muted); }}
    .trial-detail-fields dd {{ margin: 4px 0 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }}
    .trial-change-section .trial-detail-fields {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .trial-change-section .trial-detail-fields > div:only-child {{ grid-column: 1 / -1; }}
    .trial-detail-note {{ font-size: 12px; color: var(--muted); margin: 8px 0 0; }}
    .quota-limit-notice {{ padding: 12px; border-left: 3px solid var(--danger); background: var(--soft); color: var(--ink); font-size: 14px; line-height: 1.6; }}
    .trial-submission-state {{ margin: 12px 0 0; font-size: 13px; padding-left: 10px; border-left: 3px solid var(--accent); }}
    .trial-call-table {{ width: 100%; min-width: 520px; table-layout: auto; font-size: 13px; }}
    .trial-call-table td {{ overflow-wrap: anywhere; }}
    .trial-call-table td:nth-child(n+3) {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
    .trial-cost-table {{ min-width: 780px; }}
    .trial-cost-table th {{ white-space: nowrap; }}
    .trial-cost-table td:nth-child(2) {{ min-width: 180px; }}
    .trial-cost-table td strong {{ font-size: 13px; font-weight: 600; }}
    .trial-cost-table td small {{ display: block; margin-top: 5px; color: var(--muted); font-size: 11px; white-space: normal; }}
    .trial-cost-table td:nth-child(n+3) {{ text-align: right; }}
    .trial-cost-basis {{ margin-top: 16px; font-size: 12px; color: var(--muted); }}
    .trial-cost-basis .trial-detail-fields {{ margin-top: 12px; }}
    .trial-usage-list {{ display: none; }}
    @media (max-width: 640px) {{
      .trial-detail-dialog .modal-head {{ padding: 14px 16px; }}
      #trial-detail-body {{ padding: 0 16px 16px; }}
      .trial-detail-overview {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px 12px; padding: 18px 0; }}
      .trial-detail-overview dd strong {{ font-size: 18px; }}
      .trial-detail-fields {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
      .trial-cost-desktop {{ display: none; }}
      .trial-usage-list {{ display: block; }}
      .trial-usage-row {{ padding: 14px 0; border-bottom: 1px solid var(--line); }}
      .trial-usage-row header {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(90px, auto); gap: 12px; align-items: start; }}
      .trial-usage-row strong {{ font-size: 13px; }}
      .trial-usage-row small {{ display: block; font-size: 11px; margin-top: 4px; color: var(--muted); overflow-wrap: anywhere; }}
      .trial-usage-cost {{ text-align: right; font-variant-numeric: tabular-nums; }}
      .trial-usage-row .trial-detail-fields {{ grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 12px 0 0; }}
      .trial-usage-row .trial-detail-fields dt {{ font-size: 10px; }}
      .trial-usage-row .trial-detail-fields dd {{ font-size: 12px; }}
    }}
    .insight-modal {{ width: min(920px, 100%); }}
    .insight-lead {{ margin: 0 0 18px; color: var(--muted); font-size: 18px; line-height: 1.5; }}
    .insight-description {{ margin: 0 0 18px; color: var(--muted); line-height: 1.65; }}
    .insight-form textarea {{ min-height: 150px; }}
    .insight-form button {{ width: 100%; }}
    ul {{ margin: 0; padding-left: 20px; line-height: 1.7; }}
    li form {{ margin-top: 8px; display: grid; gap: 8px; }}
    .feedback-request-card {{ margin-bottom: 14px; border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 7px; padding: 16px; list-style: none; }}
    .feedback-type {{ display: inline-block; margin-bottom: 9px; border-radius: 5px; padding: 4px 7px; background: #e8f5f2; color: #086b60; font-size: 12px; font-weight: 700; }}
    .feedback-problem {{ font-size: 16px; line-height: 1.55; }}
    .feedback-evidence-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 8px; margin: 12px 0; }}
    .feedback-evidence {{ display: grid; gap: 4px; border-radius: 6px; padding: 10px; background: var(--soft); }}
    .feedback-evidence span, .feedback-evidence small {{ color: var(--muted); }}
    .feedback-evidence strong {{ font-size: 17px; }}
    .feedback-options {{ display: grid; gap: 8px; }}
    .feedback-option {{ display: flex; gap: 9px; align-items: flex-start; border: 1px solid var(--line); border-radius: 6px; padding: 10px; cursor: pointer; }}
    .feedback-option input {{ width: auto; margin-top: 3px; }}
    .feedback-option span {{ display: grid; gap: 3px; }}
    .feedback-option small {{ color: var(--muted); font-weight: 400; line-height: 1.45; }}
    .feedback-default {{ border-radius: 6px; padding: 10px; background: var(--soft); color: var(--muted); }}
    .feedback-execution-note {{ border-radius: 6px; padding: 10px; background: #fff4d6; color: #76520b; }}
    :root {{ --floating-action-bottom: max(44px, calc(env(safe-area-inset-bottom) + 24px)); --chat-widget-bottom: calc(var(--floating-action-bottom) + 70px); --qa-widget-bottom: calc(var(--floating-action-bottom) + 70px); }}
    .chat-fab {{ position: fixed; right: 24px; bottom: var(--floating-action-bottom); z-index: 30; width: 58px; height: 58px; border-radius: 50%; box-shadow: 0 10px 24px rgba(22,32,42,.2); font-size: 16px; }}
    .qa-fab {{ position: fixed; right: 94px; bottom: var(--floating-action-bottom); z-index: 30; display: grid; place-content: center; gap: 1px; width: 58px; height: 58px; border-radius: 50%; padding: 0; box-shadow: 0 10px 24px rgba(22,32,42,.2); font-size: 11px; font-weight: 700; line-height: 1.05; }}
    .qa-unread-badge {{ position: absolute; top: -7px; right: -7px; min-width: 20px; height: 20px; display: grid; place-items: center; box-sizing: border-box; border: 2px solid #fff; border-radius: 999px; background: #ef4444; color: #fff; font-size: 11px; font-weight: 700; line-height: 1; box-shadow: 0 2px 6px rgba(22,32,42,.22); }}
    .primary-catalog-link {{ border-color: var(--accent); background: var(--accent); color: #fff; font-size: 15px; font-weight: 700; padding: 9px 13px; box-shadow: 0 3px 9px rgba(20,128,112,.18); }}
    .primary-catalog-link:hover, .primary-catalog-link:focus-visible {{ background: #0d594e; border-color: #0d594e; color: #fff; outline: none; }}
    .qa-widget {{ position: fixed; right: 94px; bottom: var(--qa-widget-bottom); z-index: 31; width: 360px; max-width: calc(100vw - 48px); height: min(520px, calc(100dvh - var(--qa-widget-bottom) - 16px)); min-height: 0; max-height: calc(100dvh - var(--qa-widget-bottom) - 16px); border: 1px solid var(--line); border-radius: 8px; background: var(--panel); box-shadow: 0 18px 46px rgba(22,32,42,.22); display: flex; flex-direction: column; overflow: hidden; }}
    .qa-widget .chat-widget-head {{ padding: 14px; }}
    .qa-item {{ margin-bottom: 10px; border: 1px solid var(--line); border-radius: 7px; padding: 10px 12px; background: var(--soft); }}
    .qa-item p {{ margin: 0 0 6px; line-height: 1.5; }}
    .qa-user {{ display: block; margin-bottom: 6px; color: var(--muted); font-size: 12px; font-weight: 700; }}
    .qa-status {{ display: inline-block; border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 700; }}
    .qa-status.pending {{ background: #fff4d6; color: #76520b; }}
    .qa-status.answered {{ background: #e8f5f2; color: #086b60; }}
    .qa-answer {{ margin-top: 8px; border-top: 1px solid var(--line); padding-top: 8px; color: var(--ink); }}
    .access-banner {{ display: flex; align-items: center; gap: 12px; margin: 16px 0; border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 6px; padding: 12px 14px; background: #f7fbfa; }}
    .access-banner.readonly {{ border-left-color: #d9a441; background: #fffaf0; }}
    .access-banner span {{ color: var(--muted); }}
    .catalog-shell {{ max-width: 1180px; margin: 0 auto; }}
    .catalog-topbar {{ display: flex; align-items: center; min-height: 42px; margin-bottom: 12px; }}
    .back-button {{ width: 40px; height: 40px; display: inline-grid; place-items: center; border: 1px solid var(--line); border-radius: 50%; background: #fff; color: var(--ink); font-size: 24px; line-height: 1; text-decoration: none; box-shadow: 0 4px 12px rgba(22,32,42,.08); }}
    .back-button:hover, .back-button:focus-visible {{ border-color: var(--accent); color: var(--accent); outline: none; }}
    .compact-header {{ margin-bottom: 20px; }}
    .registered-users {{ margin-bottom: 16px; }}
    .registered-users-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin-bottom: 12px; }}
    .registered-users-head h2 {{ margin: 0; }}
    .registered-users-head span {{ color: var(--muted); font-size: 13px; }}
    .registered-user-list {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0; padding: 0; list-style: none; }}
    .registered-user {{ display: flex; align-items: baseline; gap: 8px; min-width: 220px; border: 1px solid var(--line); border-radius: 7px; padding: 10px 12px; background: #fff; }}
    .registered-user span {{ color: var(--muted); font-size: 13px; }}
    .experiment-grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
    .experiment-card {{ position: relative; display: grid; grid-template-columns: minmax(0, 1fr) minmax(170px, 220px) auto; align-items: center; gap: 22px; min-height: 118px; border: 1px solid var(--line); border-radius: 8px; padding: 18px 20px; background: #fff; transition: border-color .15s ease, box-shadow .15s ease; }}
    .experiment-card:hover {{ border-color: var(--accent); box-shadow: 0 8px 20px rgba(22,32,42,.08); }}
    .experiment-card-open {{ position: absolute; inset: 0; z-index: 1; border-radius: 8px; }}
    .experiment-card-main, .experiment-card dl {{ position: relative; z-index: 2; pointer-events: none; }}
    .experiment-card-tags {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .experiment-card h2 {{ margin: 10px 0 4px; font-size: 18px; }}
    .experiment-id, .muted {{ color: var(--muted); }}
    .experiment-card dl, .experiment-card dl div {{ margin: 0; }}
    .experiment-card dl div {{ display: flex; justify-content: space-between; gap: 12px; border-top: 1px solid var(--line); padding-top: 12px; }}
    .experiment-card dt {{ color: var(--muted); }}
    .experiment-card dd {{ margin: 0; font-weight: 700; }}
    .experiment-card-actions {{ position: relative; z-index: 2; display: flex; align-items: center; justify-content: flex-end; gap: 8px; }}
    .experiment-card-actions form {{ margin: 0; }}
    .mine-label {{ display: inline-block; border: 1px solid #9bcac2; border-radius: 999px; padding: 4px 8px; background: #e8f5f2; color: #086b60; font-size: 12px; font-weight: 700; }}
    .status-pill {{ display: inline-block; border-radius: 999px; padding: 4px 8px; background: #edf3f1; color: #43524e; font-size: 12px; font-weight: 700; }}
    .button-link {{ display: inline-flex; min-height: 38px; align-items: center; border-radius: 6px; padding: 8px 12px; background: var(--accent); color: #fff; font-weight: 700; text-decoration: none; }}
    .button-link.secondary {{ border: 1px solid var(--line); background: #fff; color: var(--ink); }}
    .assignment-form {{ display: grid; grid-template-columns: minmax(180px, 1fr) auto; gap: 8px; }}
    .assignment-form select {{ min-width: 0; }}
    .catalog-v2-shell {{ min-height: 100vh; display: grid; grid-template-columns: 88px minmax(0, 1fr); background: #f5f4f0; }}
    .catalog-v2-sidebar {{ position: sticky; top: 0; height: 100vh; display: flex; flex-direction: column; align-items: center; gap: 26px; padding: 18px 10px; background: #182421; color: #e8efeb; }}
    .catalog-v2-logo-mark {{ display: grid; place-items: center; width: 42px; height: 42px; border-radius: 6px; background: #e7f2ec; color: #0f5b48; font-size: 11px; font-weight: 800; letter-spacing: 0; }}
    .catalog-v2-sidebar nav {{ display: grid; width: 100%; gap: 10px; }}
    .catalog-v2-sidebar nav a {{ display: grid; place-items: center; gap: 5px; min-height: 62px; border: 0; border-radius: 6px; padding: 8px 4px; background: transparent; color: #d5dfda; font-size: 11px; }}
    .catalog-v2-sidebar nav a span {{ font-size: 20px; line-height: 1; }}
    .catalog-v2-sidebar nav a b {{ font-weight: 700; }}
    .catalog-v2-sidebar nav a.active, .catalog-v2-sidebar nav a:hover {{ background: #235c4e; color: #fff; }}
    .my-experiments-menu {{ position: relative; z-index: 40; width: 100%; }}
    .my-experiments-menu summary {{ display: grid; place-items: center; gap: 5px; min-height: 62px; border-radius: 6px; padding: 8px 4px; color: #d5dfda; font-size: 11px; font-weight: 700; cursor: pointer; list-style: none; }}
    .my-experiments-menu summary::-webkit-details-marker {{ display: none; }}
    .my-experiments-menu summary span {{ font-size: 20px; line-height: 1; }}
    .my-experiments-menu[open] summary, .my-experiments-menu summary:hover, .my-experiments-menu.active summary {{ background: #235c4e; color: #fff; }}
    .my-experiments-menu > div {{ position: absolute; top: 0; left: calc(100% + 12px); display: grid; min-width: 220px; max-width: 300px; gap: 4px; border: 1px solid #d8e0dd; border-radius: 8px; padding: 10px; background: #fff; box-shadow: 0 16px 36px rgba(15,29,25,.22); }}
    .my-experiments-menu > div strong {{ padding: 4px 7px 7px; color: #68746f; font-size: 11px; }}
    .my-experiments-menu > div a {{ display: block; min-height: auto; border-radius: 5px; padding: 9px 10px; color: #1e342e; font-size: 13px; line-height: 1.35; overflow-wrap: anywhere; }}
    .my-experiments-menu > div a:hover {{ background: #edf7f2; color: #0e5948; }}
    .catalog-v2-main {{ min-width: 0; }}
    .catalog-v2-header {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; min-height: 72px; padding: 0 32px; border-bottom: 1px solid #dedfd9; background: rgba(255,255,255,.72); }}
    .catalog-v2-brand {{ display: inline-flex; align-items: center; gap: 11px; color: #102923; font-size: 23px; }}
    .catalog-v2-brand span {{ position: relative; width: 25px; height: 25px; background: #12614d; }}
    .catalog-v2-brand span::after {{ content: ""; position: absolute; width: 11px; height: 11px; right: -4px; bottom: -4px; border: 3px solid #f5f4f0; background: #4b9379; }}
    .catalog-v2-actions {{ align-items: center; }}
    .catalog-v2-actions > a:not(.tutorial-help-link) {{ border: 0; padding: 8px 0 8px 16px; border-left: 1px solid #d6d9d6; background: transparent; color: #263d36; font-weight: 700; }}
    .catalog-v2-actions > a.primary-catalog-link:not(.tutorial-help-link) {{ display: inline-flex; flex: 0 0 auto; width: auto; min-width: max-content; box-sizing: border-box; align-items: center; justify-content: center; white-space: nowrap; line-height: 1.4; border: 1px solid var(--accent); padding: 9px 13px; background: var(--accent); color: #fff; }}
    .catalog-v2-content {{ max-width: 1480px; margin: 0 auto; padding: 28px 32px 48px; }}
    .catalog-v2-content.dashboard-shell {{ max-width: 1240px; }}
    .catalog-v2-content.experiment-dashboard {{ padding-bottom: 120px; scroll-padding-bottom: 120px; }}
    .catalog-v2-users {{ display: flex; align-items: center; gap: 24px; min-height: 92px; margin-bottom: 28px; border: 1px solid #e1e3df; border-radius: 8px; padding: 18px 22px; background: #fff; }}
    .catalog-v2-users h2 {{ min-width: 156px; margin: 0; font-size: 17px; }}
    .catalog-v2-users h2 span {{ color: #12614d; }}
    .catalog-v2-users ul {{ display: flex; flex: 1; flex-wrap: wrap; gap: 16px; margin: 0; padding: 0; list-style: none; }}
    .catalog-v2-user {{ display: flex; align-items: center; gap: 8px; min-width: 132px; padding-right: 16px; border-right: 1px solid #e7e8e5; }}
    .catalog-v2-user:last-child {{ border-right: 0; }}
    .catalog-v2-user span:last-child {{ display: grid; gap: 2px; }}
    .catalog-v2-user small {{ color: #6b7671; font-size: 11px; }}
    .catalog-v2-avatar {{ display: inline-grid; flex: 0 0 auto; place-items: center; width: 42px; height: 42px; border-radius: 50%; background: #e3f0e9; color: #145947; font-size: 15px; font-weight: 800; }}
    .catalog-v2-avatar.small {{ width: 32px; height: 32px; margin-right: 7px; background: #e8edf2; color: #40566f; font-size: 12px; }}
    .catalog-v2-layout {{ display: grid; grid-template-columns: minmax(0, 1fr) 280px; gap: 34px; align-items: start; }}
    .catalog-v2-layout--quiet {{ grid-template-columns: minmax(0, 1fr) 280px; }}
    .catalog-v2-intro {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 16px; }}
    .catalog-v2-intro h1 {{ font-size: 31px; }}
    .catalog-v2-add-experiment {{ flex: 0 0 auto; margin-bottom: 2px; border-color: #12614d; background: #12614d; color: #fff; box-shadow: 0 5px 12px rgba(18,97,77,.18); }}
    .catalog-v2-add-experiment:hover, .catalog-v2-add-experiment:focus-visible {{ border-color: #0f4e3e; background: #0f4e3e; color: #fff; }}
    .catalog-v2-list {{ border-top: 1px solid #dfe3df; }}
    .catalog-v2-row {{ position: relative; display: grid; grid-template-columns: 10px minmax(0, 1fr) 158px 120px; align-items: center; gap: 20px; min-height: 132px; border-bottom: 1px solid #dfe3df; padding: 24px 18px; background: #fff; transition: background .15s ease, box-shadow .15s ease; }}
    .catalog-v2-row.running {{ background: #f1faf6; }}
    .catalog-v2-row.review {{ background: #f5f7fa; }}
    .catalog-v2-row.stopped {{ background: #fff5f4; }}
    .catalog-v2-row:hover {{ background: #edf7f2; box-shadow: inset 3px 0 0 #2b8067; }}
    .catalog-v2-row.stopped:hover {{ background: #fff0ee; box-shadow: inset 3px 0 0 #bd4a45; }}
    .catalog-v2-open {{ position: absolute; inset: 0; z-index: 1; }}
    .catalog-v2-state-dot {{ width: 9px; height: 68px; border-radius: 999px; background: #7a8895; }}
    .catalog-v2-state-dot.running, .catalog-v2-activity-dot.running {{ background: #16806a; }}
    .catalog-v2-state-dot.ready, .catalog-v2-activity-dot.ready {{ background: #cc8a18; }}
    .catalog-v2-activity-dot.registered {{ background: #238b7a; }}
    .catalog-v2-state-dot.review, .catalog-v2-activity-dot.review {{ background: #748292; }}
    .catalog-v2-state-dot.stopped, .catalog-v2-activity-dot.stopped {{ background: #bd4a45; }}
    .catalog-v2-experiment, .catalog-v2-owner, .catalog-v2-latest {{ position: relative; z-index: 2; pointer-events: none; }}
    .catalog-v2-experiment > div {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .catalog-v2-state, .catalog-v2-mine {{ display: inline-block; border-radius: 999px; padding: 5px 10px; font-size: 12px; font-weight: 800; }}
    .catalog-v2-state.running {{ background: #e1f2ea; color: #16634f; }}
    .catalog-v2-state.ready {{ background: #fff0d4; color: #95610a; }}
    .catalog-v2-state.review {{ background: #e9eef3; color: #4e6070; }}
    .catalog-v2-state.stopped {{ background: #f8e2e1; color: #a43632; }}
    .catalog-v2-mine {{ border: 1px solid #9bcab9; background: #fff; color: #176451; }}
    .catalog-v2-experiment h2 {{ margin: 10px 0 6px; font-size: 19px; }}
    .catalog-v2-experiment p {{ margin: 0; color: #66736d; font-size: 14px; line-height: 1.5; }}
    .catalog-v2-owner, .catalog-v2-latest {{ margin: 0; }}
    .catalog-v2-owner dt, .catalog-v2-latest dt {{ color: #7b8781; font-size: 11px; letter-spacing: 0; }}
    .catalog-v2-owner dd, .catalog-v2-latest dd {{ display: flex; align-items: center; margin: 7px 0 0; color: #22342e; font-size: 13px; font-weight: 800; }}
    .catalog-v2-claim {{ position: relative; z-index: 3; grid-column: 2 / -1; margin: -3px 0 0; }}
    .catalog-v2-claim button {{ padding: 7px 10px; font-size: 12px; }}
    .catalog-v2-activity {{ border-left: 1px solid #dddeda; padding-left: 24px; }}
    .catalog-v2-activity > div {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }}
    .catalog-v2-activity h2 {{ margin: 0; font-size: 18px; }}
    .catalog-v2-activity a {{ font-size: 12px; font-weight: 700; }}
    .catalog-v2-activity ul {{ display: grid; gap: 0; margin: 0; padding: 0; list-style: none; }}
    .catalog-v2-activity li {{ display: grid; grid-template-columns: 9px minmax(0, 1fr); gap: 10px; padding: 14px 0; border-top: 1px solid #e1e4e0; }}
    .catalog-v2-activity li:first-child {{ border-top: 0; }}
    .catalog-v2-activity[data-activity-empty="true"] {{ align-self: start; border: 1px solid #dfe3df; border-radius: 8px; padding: 16px; background: rgba(255,255,255,.54); }}
    .catalog-v2-activity[data-activity-empty="true"] > div {{ margin-bottom: 6px; }}
    .catalog-v2-activity li.catalog-v2-activity-empty {{ display: block; padding: 6px 0 0; border: 0; color: #75837c; font-size: 12px; line-height: 1.55; }}
    .catalog-v2-activity-dot {{ width: 8px; height: 8px; margin-top: 6px; border-radius: 50%; }}
    .catalog-v2-activity strong {{ font-size: 13px; }}
    .catalog-v2-activity p {{ margin: 4px 0 0; color: #68746f; font-size: 12px; line-height: 1.45; }}
    html[data-theme="dark"] .catalog-v2-shell {{ background: #09111f; }}
    html[data-theme="dark"] .catalog-v2-sidebar {{ background: #071323; color: #d9e7f7; }}
    html[data-theme="dark"] .catalog-v2-logo-mark {{ background: #132a43; color: #5ae3d0; }}
    html[data-theme="dark"] .catalog-v2-sidebar nav a {{ color: #aabdd3; }}
    html[data-theme="dark"] .catalog-v2-sidebar nav a.active, html[data-theme="dark"] .catalog-v2-sidebar nav a:hover {{ background: #12314a; color: #fff; }}
    html[data-theme="dark"] .my-experiments-menu summary {{ color: #aabdd3; }}
    html[data-theme="dark"] .my-experiments-menu[open] summary, html[data-theme="dark"] .my-experiments-menu summary:hover, html[data-theme="dark"] .my-experiments-menu.active summary {{ background: #12314a; color: #fff; }}
    html[data-theme="dark"] .my-experiments-menu > div {{ border-color: #273b56; background: #101c2d; box-shadow: 0 16px 36px rgba(0,0,0,.35); }}
    html[data-theme="dark"] .my-experiments-menu > div strong {{ color: #9aabc2; }}
    html[data-theme="dark"] .my-experiments-menu > div a {{ color: #e5effb; }}
    html[data-theme="dark"] .my-experiments-menu > div a:hover {{ background: #16314a; color: #68e7d5; }}
    html[data-theme="dark"] .catalog-v2-header {{ border-color: #273b56; background: #0c1829; }}
    html[data-theme="dark"] .catalog-v2-brand {{ color: #eef6ff; }}
    html[data-theme="dark"] .catalog-v2-brand span {{ background: #35d5c2; }}
    html[data-theme="dark"] .catalog-v2-brand span::after {{ border-color: #0c1829; background: #4386e8; }}
    html[data-theme="dark"] .catalog-v2-actions > a:not(.tutorial-help-link) {{ border-color: #273b56; color: #d7e4f4; }}
    html[data-theme="dark"] .catalog-v2-users {{ border-color: #273b56; background: #101c2d; }}
    html[data-theme="dark"] .catalog-v2-user {{ border-color: #273b56; }}
    html[data-theme="dark"] .catalog-v2-user small, html[data-theme="dark"] .catalog-v2-experiment p, html[data-theme="dark"] .catalog-v2-activity p {{ color: #9aabc2; }}
    html[data-theme="dark"] .catalog-v2-avatar {{ background: #183653; color: #83eadc; }}
    html[data-theme="dark"] .catalog-v2-avatar.small {{ background: #243b57; color: #d4e4f7; }}
    html[data-theme="dark"] .catalog-v2-list {{ border-color: #273b56; }}
    html[data-theme="dark"] .catalog-v2-row {{ border-color: #273b56; background: #101c2d; }}
    html[data-theme="dark"] .catalog-v2-row.running {{ background: #102b31; }}
    html[data-theme="dark"] .catalog-v2-row.review {{ background: #17263a; }}
    html[data-theme="dark"] .catalog-v2-row.stopped {{ background: #321d28; }}
    html[data-theme="dark"] .catalog-v2-row:hover {{ background: #152d3b; box-shadow: inset 3px 0 0 #35d5c2; }}
    html[data-theme="dark"] .catalog-v2-row.stopped:hover {{ background: #3d202c; box-shadow: inset 3px 0 0 #ef7777; }}
    html[data-theme="dark"] .catalog-v2-state.running {{ background: #153e42; color: #75f1df; }}
    html[data-theme="dark"] .catalog-v2-state.ready {{ background: #49391a; color: #f2cd78; }}
    html[data-theme="dark"] .catalog-v2-state.review {{ background: #293d56; color: #c9d9ec; }}
    html[data-theme="dark"] .catalog-v2-state.stopped {{ background: #4c2731; color: #ffb5b5; }}
    html[data-theme="dark"] .catalog-v2-mine {{ border-color: #267d75; background: #102b31; color: #75f1df; }}
    html[data-theme="dark"] .catalog-v2-experiment h2, html[data-theme="dark"] .catalog-v2-owner dd, html[data-theme="dark"] .catalog-v2-latest dd {{ color: #eef6ff; }}
    html[data-theme="dark"] .catalog-v2-owner dt, html[data-theme="dark"] .catalog-v2-latest dt {{ color: #8fa4bb; }}
    html[data-theme="dark"] .catalog-v2-activity {{ border-color: #273b56; }}
    html[data-theme="dark"] .catalog-v2-activity li {{ border-color: #273b56; }}
    html[data-theme="dark"] .catalog-v2-activity[data-activity-empty="true"] {{ border-color: #273b56; background: #101c2d; }}
    html[data-theme="dark"] .catalog-v2-activity-empty {{ color: #9aabc2; }}
    html[data-theme="dark"] input, html[data-theme="dark"] select, html[data-theme="dark"] textarea {{ background: #0b1727; color: #e9f1fb; }}
    html[data-theme="dark"] th, html[data-theme="dark"] .analysis-box, html[data-theme="dark"] .chat-history-toolbar, html[data-theme="dark"] .chat-boundary, html[data-theme="dark"] .chat-widget .chat-form {{ background: #101c2d; }}
    html[data-theme="dark"] .artifact-chip, html[data-theme="dark"] .pagination button, html[data-theme="dark"] .back-button, html[data-theme="dark"] .registered-user, html[data-theme="dark"] .experiment-card, html[data-theme="dark"] .button-link.secondary, html[data-theme="dark"] .document-view {{ background: #101c2d; color: #e9f1fb; }}
    html[data-theme="dark"] .chat-message.system, html[data-theme="dark"] .feedback-execution-note, html[data-theme="dark"] .qa-status.pending {{ background: #49391a; color: #f2cd78; }}
    html[data-theme="dark"] .access-banner {{ background: #102b31; }}
    html[data-theme="dark"] .access-banner.readonly {{ background: #302817; }}
    html[data-theme="dark"] .catalog-tour-card {{ background: #101c2d; }}
    #catalog-tour, #dashboard-tour {{ position: fixed; inset: 0; z-index: 80; }}
    .catalog-tour[data-interactive] {{ pointer-events: none; }}
    .catalog-tour-blocker {{ position: absolute; inset: 0; pointer-events: auto; }}
    .catalog-tour-spotlight {{ position: fixed; z-index: 0; border: 2px solid #61b9ad; border-radius: 10px; box-shadow: 0 0 0 100vmax rgba(12, 19, 27, .62); pointer-events: none; transition: top .18s ease, left .18s ease, width .18s ease, height .18s ease; }}
    .catalog-tour[data-interactive] .catalog-tour-spotlight {{ transition: none; }}
    .catalog-tour-card {{ position: fixed; z-index: 1; width: min(348px, calc(100vw - 32px)); max-height: calc(100dvh - 16px); overflow-y: auto; border: 1px solid var(--line); border-radius: 8px; padding: 18px; background: #fff; box-shadow: 0 18px 42px rgba(12, 19, 27, .3); pointer-events: auto; }}
    .catalog-tour-step {{ margin: 0 0 8px; color: var(--accent); font-size: 12px; font-weight: 700; }}
    .catalog-tour-card h2 {{ margin-bottom: 8px; }}
    .catalog-tour-card p {{ margin: 0; color: var(--muted); line-height: 1.55; }}
    .catalog-tour-actions {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-top: 18px; }}
    .catalog-tour-actions button {{ margin: 0; }}
    .catalog-tour-navigation {{ display: flex; align-items: center; gap: 8px; }}
    .catalog-tour-previous {{ background: transparent; color: var(--ink); border: 1px solid var(--line); }}
    .catalog-tour-previous:disabled {{ opacity: .45; cursor: default; }}
    .catalog-tour-skip {{ border: 0; padding: 8px 0; background: transparent; color: var(--muted); font-weight: 700; }}
    @media (max-width: 900px) {{
      .catalog-v2-shell {{ grid-template-columns: 1fr; }}
      .catalog-v2-sidebar {{ position: static; width: 100%; height: auto; flex-direction: row; justify-content: space-between; padding: 8px 14px; }}
      .catalog-v2-logo-mark {{ width: 34px; height: 34px; }}
      .catalog-v2-sidebar nav {{ display: flex; width: auto; gap: 4px; }}
      .catalog-v2-sidebar nav a {{ min-height: 38px; padding: 7px 9px; }}
      .catalog-v2-sidebar nav a b {{ display: none; }}
      .my-experiments-menu {{ width: auto; }}
      .my-experiments-menu summary {{ min-height: 38px; padding: 7px 9px; }}
      .my-experiments-menu summary b {{ display: none; }}
      .my-experiments-menu > div {{ top: calc(100% + 8px); left: 0; min-width: min(280px, calc(100vw - 28px)); }}
      .catalog-v2-header {{ min-height: 62px; padding: 0 16px; }}
      .catalog-v2-content {{ padding: 18px 14px 42px; }}
      .catalog-v2-content.experiment-dashboard {{ padding-bottom: 112px; scroll-padding-bottom: 112px; }}
      .catalog-v2-layout {{ grid-template-columns: 1fr; }}
      .catalog-v2-intro {{ align-items: flex-start; }}
      .catalog-v2-activity {{ border-top: 1px solid #dddeda; border-left: 0; padding: 20px 0 0; }}
      .catalog-v2-activity ul {{ grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 18px; }}
      :root {{ --qa-widget-bottom: calc(var(--floating-action-bottom) + 140px); }}
      .qa-fab {{ right: 16px; bottom: calc(var(--floating-action-bottom) + 70px); }}
      .qa-widget {{ right: 16px; width: calc(100vw - 32px); }}
    }}
    @media (max-width: 620px) {{
      .catalog-v2-header {{ align-items: stretch; flex-direction: column; gap: 10px; padding: 12px 16px; }}
      .catalog-v2-brand {{ font-size: 19px; }}
      .catalog-v2-actions {{ width: 100%; justify-content: flex-start; gap: 8px; }}
      .catalog-v2-header .user-chip {{ display: inline-flex; min-width: 0; padding: 8px 9px; font-size: 12px; white-space: nowrap; }}
      .catalog-v2-header .logout-form {{ display: block; }}
      .catalog-v2-header .logout-form button {{ padding: 8px 10px; font-size: 12px; white-space: nowrap; }}
      .catalog-v2-intro {{ display: grid; }}
      .catalog-v2-add-experiment {{ width: 100%; }}
      .catalog-v2-users {{ align-items: flex-start; flex-direction: column; gap: 12px; padding: 16px; }}
      .catalog-v2-users h2 {{ min-width: 0; }}
      .catalog-v2-users ul {{ width: 100%; display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
      .catalog-v2-user {{ min-width: 0; border-right: 0; padding-right: 0; }}
      .catalog-v2-row {{ grid-template-columns: 7px minmax(0, 1fr) auto; gap: 12px; min-height: 0; padding: 14px; }}
      .catalog-v2-state-dot {{ height: 68px; }}
      .catalog-v2-owner, .catalog-v2-latest {{ display: flex; grid-column: 2 / -1; align-items: baseline; gap: 8px; }}
      .catalog-v2-owner dt, .catalog-v2-latest dt {{ flex: 0 0 auto; }}
      .catalog-v2-owner dd, .catalog-v2-latest dd {{ margin: 0; font-size: 12px; }}
      .catalog-v2-claim {{ grid-column: 2 / -1; }}
      .catalog-v2-activity ul {{ grid-template-columns: 1fr; }}
      .experiment-card {{ grid-template-columns: 1fr; align-items: start; gap: 12px; min-height: 0; }}
      .experiment-card-actions {{ justify-content: flex-start; }}
      .catalog-tour-card {{ padding: 16px; }}
      .dashboard-desktop-utilities {{ display: none; }}
      .dashboard-mobile-utilities {{ display: block; }}
      .trial-table-wrap {{ display: none; }}
      .mobile-trial-list {{ display: grid; gap: 10px; }}
    }}
    .chat-widget {{ position: fixed; right: 24px; bottom: var(--chat-widget-bottom); z-index: 31; width: 390px; min-width: 390px; max-width: calc(100vw - 48px); height: min(620px, calc(100dvh - var(--chat-widget-bottom) - 16px)); min-height: 0; max-height: calc(100dvh - var(--chat-widget-bottom) - 16px); border: 1px solid var(--line); border-radius: 8px; background: var(--panel); box-shadow: 0 18px 46px rgba(22,32,42,.22); display: flex; flex-direction: column; overflow: hidden; }}
    .chat-resize-handle {{ position: absolute; top: 0; left: 0; z-index: 2; width: 28px; height: 28px; padding: 0; border-radius: 7px 0 7px 0; background: transparent; color: var(--muted); cursor: nwse-resize; touch-action: none; }}
    .chat-resize-handle::before, .chat-resize-handle::after {{ content: ""; position: absolute; left: 7px; top: 7px; width: 9px; height: 1px; background: currentColor; transform: rotate(-45deg); transform-origin: left center; }}
    .chat-resize-handle::after {{ left: 7px; top: 12px; width: 15px; }}
    .chat-resize-handle:hover, .chat-resize-handle:focus-visible {{ background: var(--soft); color: var(--accent); }}
    .chat-widget.is-resizing {{ user-select: none; }}
    .chat-widget-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 14px 14px 12px 36px; border-bottom: 1px solid var(--line); }}
    .chat-widget-head div {{ display: grid; gap: 3px; }}
    .chat-widget-head span {{ color: var(--muted); font-size: 12px; }}
    .chat-boundary {{ margin: 0; padding: 9px 14px; border-bottom: 1px solid var(--line); background: #f5f8fa; color: var(--muted); font-size: 12px; line-height: 1.45; }}
    .chat-history-toolbar {{ display: grid; grid-template-columns: minmax(0, 1fr) 36px; gap: 8px; padding: 10px 12px; border-bottom: 1px solid var(--line); background: #fff; }}
    .chat-history-toolbar select {{ min-width: 0; height: 36px; padding: 5px 30px 5px 9px; font-size: 13px; }}
    .chat-new-session {{ width: 36px; height: 36px; padding: 0; border-radius: 50%; background: var(--soft); color: var(--ink); font-size: 22px; line-height: 1; }}
    .interaction-boundary {{ margin: 0 0 18px; padding: 10px 12px; border-left: 3px solid var(--accent); background: var(--soft); color: var(--muted); line-height: 1.5; }}
    .chat-close {{ width: 34px; height: 34px; border-radius: 50%; padding: 0; background: var(--soft); color: var(--ink); font-size: 18px; }}
    .chat-log {{ display: grid; gap: 10px; margin-bottom: 10px; max-height: 420px; overflow-y: auto; }}
    .chat-widget .chat-log {{ flex: 1 1 auto; min-height: 0; max-height: none; margin: 0; padding: 14px; align-content: start; }}
    .chat-message {{ display: grid; gap: 6px; border-radius: 8px; padding: 10px 12px; line-height: 1.55; }}
    .chat-message > span {{ white-space: pre-wrap; }}
    .chat-message-meta {{ color: var(--muted); font-size: 11px; }}
    .chat-message.user {{ justify-self: end; max-width: 86%; background: #dff2eb; color: #0d594e; }}
    .chat-message.agent {{ justify-self: start; max-width: 100%; background: var(--soft); color: var(--ink); }}
    .chat-message.system {{ justify-self: stretch; background: #fff4d6; color: #76520b; }}
    .chat-loading {{ color: var(--muted); font-size: 14px; }}
    .chat-widget .chat-form {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; padding: 12px; border-top: 1px solid var(--line); background: #fafbfc; }}
    .chat-widget .chat-form textarea {{ min-height: 44px; max-height: 120px; resize: vertical; }}
    .chat-widget .chat-form button {{ align-self: end; }}
    .answer pre, .terminal, .document-view {{ margin: 12px 0 0; padding: 12px; border-radius: 6px; background: var(--terminal-bg); color: var(--terminal-fg); white-space: pre-wrap; line-height: 1.55; overflow-x: auto; }}
    .terminal.small {{ max-height: 360px; }}
    .admin-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }}
    .document-view {{ background: #fff; color: var(--ink); border: 1px solid var(--line); font-family: Consolas, "D2Coding", "Malgun Gothic", monospace; }}
    @media (max-width: 900px) {{
      .dashboard-shell {{ padding: 14px; }}
      .experiment-dashboard {{ padding-bottom: 112px; scroll-padding-bottom: 112px; }}
      .app-header {{ flex-direction: column; }}
      .header-experiment-switch {{ width: 100%; grid-template-columns: minmax(0, 1fr) auto; }}
      .header-experiment-switch label {{ grid-column: 1 / -1; }}
      .summary-grid, .admin-grid {{ grid-template-columns: 1fr; }}
      .panel.wide {{ grid-column: auto; }}
      .inline-control, .inline-control.compact, .two {{ grid-template-columns: 1fr; }}
      .control-actions {{ align-items: stretch; }}
      .assignment-form {{ grid-template-columns: 1fr; }}
      .chat-fab {{ right: 16px; bottom: var(--floating-action-bottom); }}
      .chat-widget {{ right: 16px; width: calc(100vw - 32px) !important; min-width: 0; max-width: none; }}
      .chat-resize-handle {{ display: none; }}
      .chat-widget .chat-form {{ grid-template-columns: minmax(0, 1fr) auto; }}
    }}
    @media (max-width: 620px) {{
      .dashboard-design-v2 .summary-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .dashboard-design-v2 .metric:nth-child(2) {{ grid-column: 1 / -1; grid-row: 1; }}
      .dashboard-design-v2 .metric {{ min-height: 88px; padding: 13px; }}
      .dashboard-design-v2 .chat-fab, .dashboard-design-v2 .qa-fab {{ bottom: 16px; width: 116px; height: 44px; border: 1px solid color-mix(in srgb, var(--line) 70%, var(--accent)); border-radius: 9px; box-shadow: 0 8px 18px rgba(22,32,42,.22); }}
      .dashboard-design-v2 .chat-fab {{ right: 16px; font-size: 0; }}
      .dashboard-design-v2 .chat-fab::after {{ content: attr(data-label); font-size: 13px; }}
      .dashboard-design-v2 .qa-fab {{ right: 140px; display: flex; align-items: center; justify-content: center; gap: 4px; font-size: 12px; }}
      .dashboard-design-v2 .qa-fab > span:not(.qa-unread-badge) {{ display: inline; }}
      .dashboard-design-v2 .chat-widget, .dashboard-design-v2 .qa-widget {{ bottom: 72px; }}
      .dashboard-design-v2 .experiment-dashboard {{ padding-bottom: 86px; scroll-padding-bottom: 86px; }}
    }}
  </style>
</head>
<body>
  {body}
  <script>
    (() => {{
      const storageKey = "research-agent-theme";
      const toggle = document.getElementById("theme-toggle");
      const applyTheme = (theme) => {{
        document.documentElement.dataset.theme = theme;
        const dark = theme === "dark";
        if (toggle) {{
          toggle.setAttribute("aria-label", dark ? "라이트 모드로 전환" : "다크 모드로 전환");
          toggle.setAttribute("title", dark ? "라이트 모드로 전환" : "다크 모드로 전환");
          toggle.setAttribute("aria-pressed", String(dark));
        }}
      }};
      applyTheme(document.documentElement.dataset.theme || "light");
      toggle?.addEventListener("click", () => {{
        const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        try {{ localStorage.setItem(storageKey, nextTheme); }} catch (error) {{}}
        applyTheme(nextTheme);
      }});
    }})();
    const currentCompetition = document.getElementById("current-competition")?.value || "";
    (function setupDaconSubmissionLimit() {{
      const valueEl = document.getElementById("dacon-submission-limit-value");
      if (!valueEl) return;
      const card = valueEl.closest(".metric");
      const editToggle = document.getElementById("dacon-submission-limit-edit-toggle");
      const resetHintEl = document.getElementById("dacon-submission-limit-reset-hint");
      const editInput = document.getElementById("dacon-submission-limit-input");
      const saveButton = document.getElementById("dacon-submission-limit-save");
      const limitModal = document.getElementById("dacon-limit-modal");
      const autoSubmitRow = document.getElementById("dacon-auto-submit-row");
      const autoSubmitCheckbox = document.getElementById("dacon-auto-submit-checkbox");

      function renderValue(data) {{
        const isManual = data.status === "manual_override";
        if (data.daily_submission_limit == null) {{
          valueEl.textContent = "확인 안됨";
        }} else if (data.remaining == null) {{
          // Limit known, but the remaining count couldn't be computed (e.g.
          // no/expired DACON session token) -- show the limit alone rather
          // than a broken "?/5".
          valueEl.innerHTML = `<strong>${{data.daily_submission_limit}}</strong>회${{isManual ? " (직접입력)" : ""}}`;
        }} else {{
          valueEl.innerHTML = `<strong>${{data.remaining}}</strong> / ${{data.daily_submission_limit}}${{isManual ? " (직접입력)" : ""}}`;
        }}
        valueEl.title = data.message || "";
        if (resetHintEl) {{
          resetHintEl.textContent = data.next_reset_estimate
            ? `예상 다음 초기화: ${{data.next_reset_estimate}}`
            : "";
        }}
        if (autoSubmitCheckbox) autoSubmitCheckbox.checked = !!data.auto_submit;
      }}

      function loadDaconSubmissionLimit() {{
        fetch(`/api/dacon-submission-limit?competition=${{encodeURIComponent(currentCompetition)}}`)
          .then((response) => response.json())
          .then((data) => {{
            if (!data.applicable) {{
              if (card) card.hidden = true;
              return;
            }}
            renderValue(data);
            if (editToggle) editToggle.hidden = false;
            if (autoSubmitRow) autoSubmitRow.hidden = false;
          }})
          .catch(() => {{
            valueEl.textContent = "확인 안됨";
          }});
      }}

      if (autoSubmitCheckbox) {{
        autoSubmitCheckbox.addEventListener("change", () => {{
          const body = new URLSearchParams({{ enabled: autoSubmitCheckbox.checked ? "1" : "0", competition: currentCompetition }});
          fetch("/api/dacon-auto-submit", {{ method: "POST", body }})
            .then((response) => response.json())
            .then((data) => {{
              if (data.ok === false) {{
                autoSubmitCheckbox.checked = !autoSubmitCheckbox.checked;
                return;
              }}
              renderValue(data);
            }});
        }});
      }}

      if (saveButton && editInput) {{
        saveButton.addEventListener("click", () => {{
          const value = editInput.value;
          if (!value || Number(value) <= 0) return;
          const body = new URLSearchParams({{ value, competition: currentCompetition }});
          fetch("/api/dacon-submission-limit", {{ method: "POST", body }})
            .then((response) => response.json())
            .then((data) => {{
              if (data.ok === false) return;
              renderValue(data);
              if (limitModal) setModalOpen(limitModal, false);
              editInput.value = "";
            }});
        }});
      }}

      loadDaconSubmissionLimit();
    }})();

    document.addEventListener('click', event => {{
      const button = event.target.closest('[data-view-class-trial]');
      if (!button) return;
      const select = document.querySelector('[data-class-comparison-select]');
      if (!select || ![...select.options].some(option => option.value === button.dataset.viewClassTrial)) return;
      select.value = button.dataset.viewClassTrial;
      select.dispatchEvent(new Event('change', {{bubbles:true}}));
      select.closest('.class-comparison-panel')?.scrollIntoView({{behavior:'smooth',block:'start'}});
      select.focus({{preventScroll:true}});
    }});
    function applyModelComputeView(panel) {{
      if (!panel) return;
      const all = panel.querySelector('[data-model-compute-mode]')?.value === 'all';
      const extra = panel.querySelector('[data-model-compute-extra]')?.checked || false;
      panel.querySelectorAll('[data-compute-row]').forEach(row => {{
        row.hidden = !all && row.dataset.representative !== 'true';
      }});
      panel.querySelectorAll('[data-compute-extra]').forEach(cell => {{ cell.hidden = !extra; }});
    }}
    document.addEventListener("change", (event) => {{
      const computeControl = event.target.closest('[data-model-compute-mode], [data-model-compute-extra]');
      if (computeControl) {{ applyModelComputeView(computeControl.closest('.model-compute-panel')); return; }}
      // Delegated, not an inline <script> inside the panel itself: partial
      // refresh replaces that panel's markup via innerHTML, and a <script>
      // tag injected that way never re-executes, so a listener attached to
      // the element directly would go dead after the first live update.
      const select = event.target.closest("[data-class-comparison-select]");
      if (!select) return;
      select.closest(".class-comparison-panel")?.querySelectorAll("[data-compare-trial]").forEach((block) => {{
        block.hidden = block.getAttribute("data-compare-trial") !== select.value;
      }});
    }});

    document.addEventListener("click", (event) => {{
      const button = event.target.closest("[data-submit-trial]");
      if (!button || button.disabled) return;
      const competition = button.dataset.competition;
      const trialId = button.dataset.trialId;
      const original = button.textContent;
      button.disabled = true;
      button.textContent = "제출 중...";
      const body = new URLSearchParams({{ competition, trial_id: trialId }});
      fetch("/api/submit-trial", {{ method: "POST", body }})
        .then((response) => response.json())
        .then((data) => {{
          if (data.ok === false) {{
            button.disabled = false;
            button.textContent = original;
            window.alert(data.message || "제출에 실패했습니다.");
            return;
          }}
          window.location.reload();
        }})
        .catch(() => {{
          button.disabled = false;
          button.textContent = original;
          window.alert("제출 요청 중 오류가 발생했습니다.");
        }});
    }});

    const modalOpenButtons = document.querySelectorAll("[data-open-modal]");
    const modalCloseButtons = document.querySelectorAll("[data-close-modal]");
    document.querySelectorAll("[data-continuous-toggle]").forEach((toggle) => {{
      const countInput = toggle.closest("form")?.querySelector("[data-trial-count]");
      const stepButtons = toggle.closest("form")?.querySelectorAll("[data-trial-step]") || [];
      const syncTrialCount = () => {{
        if (!countInput) return;
        const quotaExhausted = countInput.closest("form")?.dataset.quotaRemaining === "0";
        countInput.disabled = toggle.checked || quotaExhausted;
        countInput.setAttribute("aria-disabled", countInput.disabled ? "true" : "false");
        const modeLabel = document.getElementById("control-run-mode");
        if (modeLabel) modeLabel.textContent = toggle.checked ? "중단 요청 전까지 계속" : "지정 횟수 후 종료";
        const value = countInput.valueAsNumber;
        stepButtons.forEach((button) => {{
          const decreasing = Number(button.dataset.trialStep) < 0;
          const atLimit = Number.isFinite(value) && (decreasing
            ? value <= Number(countInput.min || 1)
            : countInput.max !== "" && value >= Number(countInput.max));
          button.disabled = countInput.disabled || atLimit;
        }});
      }};
      stepButtons.forEach((button) => {{
        button.addEventListener("click", () => {{
          if (!countInput || countInput.disabled || button.disabled) return;
          const min = Number(countInput.min || 1);
          const max = countInput.max === "" ? Infinity : Number(countInput.max);
          const current = Number.isFinite(countInput.valueAsNumber) ? countInput.valueAsNumber : min;
          countInput.value = String(Math.max(min, Math.min(max, Math.trunc(current) + Number(button.dataset.trialStep))));
          countInput.dispatchEvent(new Event("input", {{ bubbles: true }}));
          countInput.dispatchEvent(new Event("change", {{ bubbles: true }}));
        }});
      }});
      countInput?.addEventListener("input", syncTrialCount);
      countInput?.addEventListener("change", syncTrialCount);
      toggle.addEventListener("change", syncTrialCount);
      syncTrialCount();
    }});
    let controlHistoryRequest = 0;
    async function loadControlHistory() {{
      const body = document.getElementById("control-history-body");
      const retry = document.getElementById("control-history-retry");
      if (!body || !retry) return;
      const request = ++controlHistoryRequest;
      body.setAttribute("aria-busy", "true");
      body.textContent = "사용량 기록을 불러오는 중입니다.";
      retry.hidden = true;
      try {{
        const competition = document.querySelector('#start-experiment-form input[name="competition"]')?.value || "";
        const response = await fetch("/api/experiment-control?" + new URLSearchParams({{ competition }}), {{ cache: "no-store" }});
        const result = await response.json();
        if (request !== controlHistoryRequest) return;
        if (!response.ok || !result.ok) throw new Error("usage_unavailable");
        body.innerHTML = result.content;
      }} catch (_) {{
        if (request !== controlHistoryRequest) return;
        body.textContent = "사용량 기록을 불러오지 못했습니다. 잠시 후 다시 시도해주세요.";
        retry.hidden = false;
      }} finally {{
        if (request === controlHistoryRequest) body.setAttribute("aria-busy", "false");
      }}
    }}
    document.getElementById("control-history-retry")?.addEventListener("click", loadControlHistory);
    if (document.getElementById("control-modal")?.hidden === false) loadControlHistory();
    function setModalOpen(modal, open) {{
      if (!modal) return;
      modal.hidden = !open;
      document.body.style.overflow = open ? "hidden" : "";
      if (open && modal.id === "control-modal") loadControlHistory();
      if (open) setTimeout(() => modal.querySelector("input, select, textarea, button")?.focus(), 0);
    }}
    modalOpenButtons.forEach((button) => {{
      button.addEventListener("click", () => setModalOpen(document.getElementById(button.dataset.openModal), true));
    }});
    modalCloseButtons.forEach((button) => {{
      button.addEventListener("click", () => setModalOpen(button.closest(".modal-backdrop"), false));
    }});
    document.querySelectorAll(".modal-backdrop").forEach((modal) => {{
      modal.addEventListener("click", (event) => {{
        if (event.target === modal) setModalOpen(modal, false);
      }});
    }});
    const startExperimentForm = document.getElementById("start-experiment-form");
    const startRequestNotice = document.getElementById("start-request-notice");
    const execution = document.getElementById("execution-active");
    const localExecution = execution?.dataset.localRefresh === "1";
    let executionPollTimer;
    let executionNoticeTimer;
    let executionRequestPending = false;
    let executionRequestVersion = 0;
    let executionNeedsNotice = false;

    function showExecutionNotice(message, detail = "", active = false) {{
      if (!startRequestNotice) return;
      clearTimeout(executionNoticeTimer);
      const title = startRequestNotice.querySelector(".personal-run-copy strong");
      if (title) {{
        title.textContent = message;
        startRequestNotice.querySelector(".personal-run-copy small").textContent = detail;
        startRequestNotice.querySelector(".personal-run-core").hidden = !active;
      }} else {{
        startRequestNotice.textContent = detail ? message + " · " + detail : message;
      }}
      startRequestNotice.hidden = false;
      if (!active) {{
        executionNoticeTimer = window.setTimeout(() => {{ startRequestNotice.hidden = true; }}, 6000);
      }}
    }}

    function updateExecutionDashboard(data) {{
      const scrollX = window.scrollX;
      const scrollY = window.scrollY;
      const update = (id, value, markup = false) => {{
        const target = document.getElementById(id);
        const property = markup ? "innerHTML" : "textContent";
        if (!target || target.dataset.executionValue === value) return;
        if (target[property].trim() !== value.trim()) {{
          const top = target.scrollTop;
          const left = target.scrollLeft;
          target[property] = value;
          target.scrollTop = top;
          target.scrollLeft = left;
        }}
        target.dataset.executionValue = value;
      }};
      const updatePreservingState = (id, value) => {{
        // Keep evaluation selection and expanded details across live updates.
        const target = document.getElementById(id);
        if (!target || target.dataset.executionValue === value) return;
        const select = target.querySelector("select[data-class-comparison-select]");
        const selectedTrial = select ? select.value : null;
        const computeMode = target.querySelector('[data-model-compute-mode]')?.value || 'representative';
        const computeExtra = target.querySelector('[data-model-compute-extra]')?.checked || false;
        // Confusion-matrix <details> live one per trial block -- key the open
        // state by that block's own trial id so a new run starting or
        // completing (which bumps the trial-list version and rebuilds every
        // block) reattaches it to the same trial instead of losing it.
        const openEvaluationDetails = new Set();
        target.querySelectorAll('[data-compare-trial]').forEach(block => {{
          block.querySelectorAll('details').forEach((node, index) => {{
            if (node.open) openEvaluationDetails.add(block.dataset.compareTrial + ':' + index);
          }});
        }});
        const openMatrixTrials = new Set();
        target.querySelectorAll("[data-compare-trial]").forEach((block) => {{
          const matrix = block.querySelector("details.class-confusion-matrix");
          if (matrix && matrix.open) openMatrixTrials.add(block.getAttribute("data-compare-trial"));
        }});
        update(id, value, true);
        const newComputeMode = target.querySelector('[data-model-compute-mode]');
        const newComputeExtra = target.querySelector('[data-model-compute-extra]');
        if (newComputeMode) newComputeMode.value = computeMode;
        if (newComputeExtra) newComputeExtra.checked = computeExtra;
        applyModelComputeView(target.querySelector('.model-compute-panel'));
        target.querySelectorAll('[data-compare-trial]').forEach(block => {{
          block.querySelectorAll('details').forEach((node, index) => {{
            node.open = openEvaluationDetails.has(block.dataset.compareTrial + ':' + index);
          }});
        }});
        const newSelect = target.querySelector("select[data-class-comparison-select]");
        if (newSelect && selectedTrial && [...newSelect.options].some((option) => option.value === selectedTrial)) {{
          newSelect.value = selectedTrial;
          target.querySelectorAll("[data-compare-trial]").forEach((block) => {{
            block.hidden = block.getAttribute("data-compare-trial") !== selectedTrial;
          }});
        }}
        target.querySelectorAll("[data-compare-trial]").forEach((block) => {{
          if (!openMatrixTrials.has(block.getAttribute("data-compare-trial"))) return;
          const matrix = block.querySelector("details.class-confusion-matrix");
          if (matrix) matrix.open = true;
        }});
      }};
      const summary = document.getElementById("execution-summary-cards");
      if (summary.dataset.executionValue !== data.summary) {{
        const template = document.createElement("template");
        template.innerHTML = data.summary;
        summary.querySelectorAll(".metric").forEach((card, index) => {{
          const incoming = template.content.children[index];
          const value = card.querySelector(".value");
          const nextValue = incoming.querySelector(".value").innerHTML;
          if (value.innerHTML !== nextValue) value.innerHTML = nextValue;
          if (card.className !== incoming.className) card.className = incoming.className;
        }});
        summary.dataset.executionValue = data.summary;
      }}
      update("execution-progress", data.progress);
      if (data.progress_panel !== undefined) updatePreservingState("execution-progress-container", data.progress_panel);
      if (data.class_comparison !== undefined) updatePreservingState("class-comparison-container", data.class_comparison);
      if (data.model_compute !== undefined) updatePreservingState("model-compute-container", data.model_compute);
      update("control-next-trial", data.next_trial);
      update("execution-repair", data.repair, true);
      const feedback = document.getElementById("experiment-feedback-button");
      if (feedback) {{
        feedback.disabled = !data.pending_count;
        feedback.textContent = `피드백 요청 (${{data.pending_count}})`;
      }}
      const startButton = document.querySelector('button[form="start-experiment-form"]');
      if (startButton && !executionRequestPending) {{
        startButton.textContent = data.repair ? "오류 확인 후 다시 실행" : "시작";
      }}
      const panel = document.getElementById("execution-trial-list");
      if (data.trials !== undefined && panel.dataset.executionValue !== data.trials) {{
        const horizontal = panel.querySelector(".trial-table-wrap")?.scrollLeft || 0;
        const page = Number(panel.querySelector('[aria-current="page"]')?.dataset.page || 1);
        const openRows = [...panel.querySelectorAll("[data-mobile-trial-row] details[open]")]
          .map((details) => details.closest("[data-mobile-trial-row]").dataset.mobileTrialRow);
        update("execution-trial-list", data.trials, true);
        initializeTrialPagination(panel, page);
        const wrap = panel.querySelector(".trial-table-wrap");
        if (wrap) wrap.scrollLeft = horizontal;
        panel.querySelectorAll("[data-mobile-trial-row]").forEach((row) => {{
          const details = row.querySelector("details");
          if (details && openRows.includes(row.dataset.mobileTrialRow)) details.open = true;
        }});
        window.lucide?.createIcons();
      }}
      execution.dataset.trialVersion = data.trial_version;
      const wasActive = execution.value === "1";
      const statusChanged = execution.dataset.status !== data.status || execution.dataset.trial !== data.trial;
      execution.value = data.active ? "1" : "0";
      execution.dataset.status = data.status;
      execution.dataset.trial = data.trial;
      if (data.active && (statusChanged || executionNeedsNotice)) {{
        const activeLabel = {{starting: "실험 시작 준비 중", running: "실험 실행 중", resuming: "실험 재개 중"}};
        showExecutionNotice(activeLabel[data.status], data.trial, true);
      }} else if (wasActive && !data.active) {{
        showExecutionNotice(data.label, data.trial);
      }}
      executionNeedsNotice = false;
      if (window.scrollX !== scrollX || window.scrollY !== scrollY) {{
        window.scrollTo({{ left: scrollX, top: scrollY, behavior: "instant" }});
      }}
    }}

    async function pollLocalExecution() {{
      if (executionRequestPending) return;
      const requestVersion = executionRequestVersion;
      const query = new URLSearchParams({{
        competition: document.getElementById("current-competition").value,
        execution: "1",
        trial_version: execution.dataset.trialVersion,
      }});
      let retry = true;
      try {{
        const response = await fetch("/api/status?" + query, {{ cache: "no-store" }});
        if (!response.ok) return;
        const data = await response.json();
        if (!data.ok || requestVersion !== executionRequestVersion) return;
        updateExecutionDashboard(data);
        retry = data.active;
      }} catch (_) {{
        // A temporary read failure must not clear the last visible status.
      }} finally {{
        if (retry && requestVersion === executionRequestVersion) scheduleLocalExecution();
      }}
    }}

    function scheduleLocalExecution(delay = 2000) {{
      clearTimeout(executionPollTimer);
      executionPollTimer = window.setTimeout(pollLocalExecution, delay);
    }}

    function submitLocalExecution(event) {{
      event.preventDefault();
      if (executionRequestPending) return;
      const form = event.currentTarget;
      const body = new URLSearchParams(new FormData(form));
      executionRequestPending = true;
      executionNeedsNotice = true;
      executionRequestVersion += 1;
      clearTimeout(executionPollTimer);
      const submitButton = event.submitter || document.querySelector(`button[form="${{form.id}}"]`);
      const busyToken = window.ResearchBusy?.begin(submitButton || form, "실험 요청을 처리하고 있습니다…");
      if (submitButton) submitButton.disabled = true;
      setModalOpen(document.getElementById("control-modal"), false);
      showExecutionNotice("요청 전송 중...", "", true);
      fetch(form.getAttribute("action"), {{ method: "POST", headers: {{ Accept: "application/json" }}, body }})
        .then(async (response) => {{
          if (!response.ok || response.redirected) throw new Error("execution_request_failed");
          const result = await response.json();
          showExecutionNotice(result.message || "실험 상태를 확인하는 중입니다.");
        }})
        .catch(() => showExecutionNotice("요청 결과를 확인하지 못했습니다. 아래 진행 로그에서 현재 상태를 확인하세요."))
        .finally(() => {{
          window.ResearchBusy?.end(busyToken);
          executionRequestPending = false;
          if (submitButton) submitButton.disabled = false;
          scheduleLocalExecution(0);
        }});
    }}

    startExperimentForm?.addEventListener("submit", (event) => {{
      if (startExperimentForm.dataset.quotaRemaining !== undefined && Number(startExperimentForm.dataset.quotaRemaining) <= 0) {{
        event.preventDefault();
        const notice = document.getElementById("start-quota-notice");
        if (notice) {{
          notice.textContent = startExperimentForm.dataset.quotaMessage;
          notice.hidden = false;
          notice.focus();
        }}
        return;
      }}
      if (localExecution) {{
        submitLocalExecution(event);
        return;
      }}
      if (startExperimentForm.dataset.submitting === "true") {{
        event.preventDefault();
        return;
      }}
      startExperimentForm.dataset.submitting = "true";
      const submitButton = event.submitter || document.querySelector('button[form="start-experiment-form"]');
      if (submitButton) {{
        submitButton.disabled = true;
        submitButton.textContent = "요청 전송 중...";
      }}
      setModalOpen(document.getElementById("control-modal"), false);
      if (startRequestNotice) startRequestNotice.hidden = false;
    }});
    if (localExecution) {{
      document.getElementById("stop-experiment-form")?.addEventListener("submit", submitLocalExecution);
      if (execution.value === "1") scheduleLocalExecution();
    }} else if (execution?.value === "1") {{
      window.setTimeout(() => window.location.reload(), 8000);
    }}
    document.addEventListener("keydown", (event) => {{
      if (event.key === "Escape") {{
        const openModal = [...document.querySelectorAll(".modal-backdrop")].find((modal) => !modal.hidden);
        if (openModal) setModalOpen(openModal, false);
      }}
    }});
    if ([...document.querySelectorAll(".modal-backdrop")].some((modal) => !modal.hidden)) {{
      document.body.style.overflow = "hidden";
    }}

    const deleteModal = document.getElementById("delete-modal");
    const deleteStepConfirm = document.getElementById("delete-step-confirm");
    const deleteStepType = document.getElementById("delete-step-type");
    const deleteYesButton = document.getElementById("delete-step-yes");
    const deleteBackButton = document.getElementById("delete-step-back");
    const deleteConfirmInput = document.getElementById("delete-confirm-input");
    const deleteConfirmSubmit = document.getElementById("delete-confirm-submit");
    function resetDeleteModal() {{
      if (!deleteStepConfirm || !deleteStepType) return;
      const direct = deleteModal?.dataset.directConfirm === "true";
      deleteStepConfirm.hidden = direct;
      deleteStepType.hidden = !direct;
      if (deleteConfirmInput) deleteConfirmInput.value = "";
      if (deleteConfirmSubmit) deleteConfirmSubmit.disabled = true;
    }}
    document.querySelectorAll('[data-open-modal="delete-modal"]').forEach((button) => {{
      button.addEventListener("click", resetDeleteModal);
    }});
    deleteYesButton?.addEventListener("click", () => {{
      deleteStepConfirm.hidden = true;
      deleteStepType.hidden = false;
      deleteConfirmInput?.focus();
    }});
    deleteBackButton?.addEventListener("click", () => setModalOpen(deleteModal, false));
    deleteConfirmInput?.addEventListener("input", () => {{
      if (!deleteConfirmSubmit) return;
      deleteConfirmSubmit.disabled = deleteConfirmInput.value !== deleteConfirmSubmit.dataset.expected;
    }});
    document.getElementById("delete-experiment-form")?.addEventListener("submit", (event) => {{
      if (!deleteConfirmInput || deleteConfirmInput.value !== deleteConfirmSubmit?.dataset.expected) {{
        event.preventDefault();
        deleteConfirmInput?.focus();
      }}
    }});

    const uploadDropZone = document.getElementById("upload-drop-zone");
    const uploadFileInput = document.getElementById("upload-file-input");
    const uploadFileList = document.getElementById("upload-file-list");
    let uploadSelectedFiles = [];
    function renderUploadFileList() {{
      if (!uploadFileList) return;
      uploadFileList.innerHTML = "";
      uploadSelectedFiles.forEach((file, index) => {{
        const item = document.createElement("li");
        const sizeKb = (file.size / 1024).toFixed(1);
        const label = document.createElement("span");
        label.textContent = `${{file.name}} (${{sizeKb}} KB)`;
        const removeButton = document.createElement("button");
        removeButton.type = "button";
        removeButton.textContent = "×";
        removeButton.addEventListener("click", () => {{
          uploadSelectedFiles.splice(index, 1);
          renderUploadFileList();
        }});
        item.appendChild(label);
        item.appendChild(removeButton);
        uploadFileList.appendChild(item);
      }});
    }}
    function addUploadFiles(fileList) {{
      Array.from(fileList || []).forEach((file) => uploadSelectedFiles.push(file));
      renderUploadFileList();
    }}
    document.querySelectorAll('[data-open-modal="new-experiment-modal"]').forEach((button) => {{
      button.addEventListener("click", () => {{
        uploadSelectedFiles = [];
        renderUploadFileList();
      }});
    }});
    uploadDropZone?.addEventListener("click", () => uploadFileInput?.click());
    uploadDropZone?.addEventListener("keydown", (event) => {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        uploadFileInput?.click();
      }}
    }});
    uploadFileInput?.addEventListener("change", (event) => {{
      addUploadFiles(event.target.files);
      uploadFileInput.value = "";
    }});
    ["dragover", "dragenter"].forEach((eventName) => {{
      uploadDropZone?.addEventListener(eventName, (event) => {{
        event.preventDefault();
        uploadDropZone.classList.add("dragover");
      }});
    }});
    ["dragleave", "dragend"].forEach((eventName) => {{
      uploadDropZone?.addEventListener(eventName, () => uploadDropZone.classList.remove("dragover"));
    }});
    uploadDropZone?.addEventListener("drop", (event) => {{
      event.preventDefault();
      uploadDropZone.classList.remove("dragover");
      addUploadFiles(event.dataTransfer?.files);
    }});

    const registerForm = document.getElementById("new-experiment-register-form");
    const registerStatus = document.getElementById("register-status");
    let registeredExperiment = null;
    registerForm?.addEventListener("submit", async (event) => {{
      const submitter = event.submitter;
      if (!submitter || submitter.value !== "new_experiment") return;
      event.preventDefault();
      submitter.disabled = true;
      if (registerStatus) registerStatus.textContent = "등록 중...";
      try {{
        if (!registeredExperiment) {{
          const formData = new FormData(registerForm);
          formData.set("action", "new_experiment");
          const response = await fetch("/api/register-experiment", {{ method: "POST", body: new URLSearchParams(formData) }});
          const registration = await response.json();
          if (!response.ok || !registration.ok) throw new Error(registration.message || "실험을 등록하지 못했습니다.");
          registeredExperiment = registration;
        }}
        const result = registeredExperiment;
        let finalMessage = result.message;
        if (uploadSelectedFiles.length) {{
          if (registerStatus) registerStatus.textContent = "데이터 업로드 중...";
          const uploadForm = new FormData();
          uploadSelectedFiles.forEach((file) => uploadForm.append("file", file, file.name));
          const uploadParams = new URLSearchParams({{ competition: result.competition }});
          const uploadResponse = await fetch("/api/upload-data?" + uploadParams, {{ method: "POST", body: uploadForm }});
          const uploadResult = await uploadResponse.json();
          if (!uploadResponse.ok || !uploadResult.ok) throw new Error(uploadResult.message || "데이터를 업로드하지 못했습니다.");
          finalMessage += ` (데이터 ${{(uploadResult.saved || []).length}}개 파일 업로드됨${{uploadResult.detected_schema?.target_column ? ` · 타깃 감지: ${{uploadResult.detected_schema.target_column}}` : ""}}${{uploadResult.detected_schema?.id_column ? ` · ID 감지: ${{uploadResult.detected_schema.id_column}}` : ""}})`;
        }}
        const successPath = registerForm.dataset.successPath || "/";
        const next = new URL(successPath, window.location.origin);
        next.searchParams.set("message", finalMessage);
        if (next.pathname === "/") next.searchParams.set("competition", result.competition);
        window.location.href = next.href;
      }} catch (error) {{
        if (registerStatus) registerStatus.textContent = registeredExperiment
          ? "실험은 등록됐습니다. 데이터 파일을 확인하고 다시 업로드하세요. " + error.message
          : error.message;
        if (registeredExperiment) submitter.textContent = "데이터 업로드 다시 시도";
        submitter.disabled = false;
      }}
    }});

    const trialDetailModal = document.getElementById("trial-detail-modal");
    const trialDetailBody = document.getElementById("trial-detail-body");
    trialDetailBody?.addEventListener("click", (event) => {{
      const target = event.target.closest("[data-detail-tab]");
      if (!target) return;
      trialDetailBody.querySelectorAll("[data-detail-tab]").forEach((tab) => {{
        const selected = tab === target;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
      }});
      trialDetailBody.querySelectorAll("[data-detail-panel]").forEach((panel) => {{
        panel.hidden = panel.dataset.detailPanel !== target.dataset.detailTab;
      }});
    }});
    trialDetailBody?.addEventListener("keydown", (event) => {{
      const current = event.target.closest("[data-detail-tab]");
      if (!current || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      const tabs = [...trialDetailBody.querySelectorAll("[data-detail-tab]")];
      const index = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
        : (tabs.indexOf(current) + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      event.preventDefault();
      tabs[index].click();
      tabs[index].focus();
    }});
    let trialDetailRequest = 0;
    async function updateTrialRanking(query, request) {{
      const section = trialDetailBody?.querySelector("[data-trial-ranking]");
      if (!section) return;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 20000);
      try {{
        const response = await fetch("/api/trial-ranking?" + query, {{ signal: controller.signal }});
        const payload = await response.json();
        if (request !== trialDetailRequest) return;
        if (!response.ok || !payload.ok) throw new Error("Ranking unavailable");
        const rank = payload.ranking;
        section.querySelector("[data-ranking-position]").textContent = rank.position;
        section.querySelector("[data-ranking-percentile]").textContent = rank.percentile;
        section.querySelector("[data-ranking-note]").textContent = rank.note;
        section.querySelector("[data-ranking-time]").textContent = rank.checked_at
          ? new Date(rank.checked_at).toLocaleString("ko-KR", {{ timeZone: "Asia/Seoul" }}) + " KST" : "미기록";
      }} catch (error) {{
        if (request === trialDetailRequest) section.querySelector("[data-ranking-note]").textContent += " · 순위 갱신을 완료하지 못했습니다.";
      }} finally {{ clearTimeout(timer); }}
    }}
    let trialDetailBusyToken = null;
    async function openTrialDetail(competition, trial) {{
        if (!trialDetailModal || !trialDetailBody) return;
        const request = ++trialDetailRequest;
        document.getElementById("trial-detail-title").textContent = trial + " 회차 상세";
        trialDetailBody.textContent = "불러오는 중...";
        setModalOpen(trialDetailModal, true);
        window.ResearchBusy?.end(trialDetailBusyToken);
        const busyToken = window.ResearchBusy?.begin(trialDetailBody, "회차 상세를 불러오고 있습니다…");
        trialDetailBusyToken = busyToken;
        try {{
          const query = new URLSearchParams({{ competition, trial }});
          const response = await fetch("/api/trial-detail?" + query);
          const payload = await response.json();
          if (request !== trialDetailRequest) return;
          if (response.ok && payload.ok) {{
            trialDetailBody.innerHTML = payload.content;
            updateTrialRanking(query, request);
          }}
          else trialDetailBody.textContent = payload.message || "회차 상세를 불러오지 못했습니다.";
        }} catch (error) {{
          if (request === trialDetailRequest) trialDetailBody.textContent = "회차 상세를 불러오지 못했습니다. 다시 시도해주세요.";
        }} finally {{
          window.ResearchBusy?.end(busyToken);
        }}
    }}
    document.addEventListener("click", (event) => {{
      const trigger = event.target.closest("[data-open-trial-detail]");
      if (trigger) openTrialDetail(trigger.dataset.detailCompetition, trigger.dataset.openTrialDetail);
    }});
    const requestedTrial = new URLSearchParams(window.location.search).get("trial_detail");
    const detailCompetition = document.getElementById("current-competition")?.value;
    if (detailCompetition && /^trial_[0-9]+$/.test(requestedTrial || "")) {{
      openTrialDetail(detailCompetition, requestedTrial);
    }}

    const artifactModal = document.getElementById("artifact-modal");
    const artifactModalTitle = document.getElementById("artifact-modal-title");
    const artifactModalPath = document.getElementById("artifact-modal-path");
    const artifactModalBody = document.getElementById("artifact-modal-body");
    let artifactRequestVersion = 0;
    let artifactBusyToken = null;
    document.addEventListener("click", async (event) => {{
      const trigger = event.target.closest("[data-open-artifact]");
      if (!trigger) return;
      const path = trigger.dataset.openArtifact;
      if (!path || !artifactModal) return;
      const requestVersion = ++artifactRequestVersion;
      if (window.resetTrialArtifact) window.resetTrialArtifact();
      if (artifactModalTitle) artifactModalTitle.textContent = trigger.textContent.trim() || "산출물";
      if (artifactModalPath) artifactModalPath.textContent = path;
      if (artifactModalBody) artifactModalBody.textContent = "불러오는 중...";
      setModalOpen(artifactModal, true);
      window.ResearchBusy?.end(artifactBusyToken);
      const busyToken = window.ResearchBusy?.begin(artifactModalBody, "문서를 불러오고 있습니다…");
      artifactBusyToken = busyToken;
      try {{
        const response = await fetch(`/api/artifact?path=${{encodeURIComponent(path)}}`);
        const payload = await response.json();
        if (requestVersion !== artifactRequestVersion) return;
        if (!response.ok || !payload.ok) {{
          if (artifactModalBody) artifactModalBody.textContent = payload.message || "산출물을 불러오지 못했습니다.";
          return;
        }}
        if (artifactModalTitle) artifactModalTitle.textContent = payload.title || "산출물";
        if (artifactModalBody) {{
          if (!window.renderTrialArtifact || !window.renderTrialArtifact(artifactModalBody, payload)) {{
            artifactModalBody.textContent = payload.content || "";
          }}
        }}
      }} catch (error) {{
        if (requestVersion !== artifactRequestVersion) return;
        if (artifactModalBody) artifactModalBody.textContent = `산출물을 불러오는 중 오류가 발생했습니다: ${{error}}`;
      }} finally {{
        window.ResearchBusy?.end(busyToken);
      }}
    }});

    function initializeTrialPagination(panel, selectedPage = 1) {{
      const trialTable = panel?.querySelector(".trial-table");
      const pagination = panel?.querySelector("[data-trial-pagination]");
      if (!trialTable || !pagination) return;
      pagination.replaceChildren();
      const rows = [...trialTable.querySelectorAll("[data-trial-row]")];
      const mobileRows = [...panel.querySelectorAll("[data-mobile-trial-row]")];
      const pageSize = Number(trialTable.dataset.pageSize || 5);
      const pageCount = Math.ceil(rows.length / pageSize);
      function showTrialPage(page) {{
        rows.forEach((row, index) => {{
          row.hidden = index < (page - 1) * pageSize || index >= page * pageSize;
        }});
        mobileRows.forEach((row, index) => {{
          row.hidden = index < (page - 1) * pageSize || index >= page * pageSize;
        }});
        pagination.querySelectorAll("button").forEach((button) => {{
          const current = Number(button.dataset.page) === page;
          button.setAttribute("aria-current", current ? "page" : "false");
        }});
      }}
      pagination.hidden = pageCount <= 1;
      if (pageCount > 1) {{
        for (let page = 1; page <= pageCount; page += 1) {{
          const button = document.createElement("button");
          button.type = "button";
          button.dataset.page = String(page);
          button.textContent = String(page);
          button.setAttribute("aria-label", `Trial 목록 ${{page}}페이지`);
          button.addEventListener("click", () => showTrialPage(page));
          pagination.appendChild(button);
        }}
        showTrialPage(Math.min(selectedPage, pageCount));
      }}
    }}

    initializeTrialPagination(document.getElementById("execution-trial-list"));

    const questionForm = document.getElementById("question-form");
    const chatLog = document.getElementById("chat-log");
    const chatWidget = document.getElementById("chat-widget");
    const chatFab = document.getElementById("chat-fab");
    const chatClose = document.getElementById("chat-close");
    const chatResizeHandle = document.getElementById("chat-resize-handle");
    const chatSessionSelect = document.getElementById("chat-session-select");
    const chatNewSession = document.getElementById("chat-new-session");
    const chatOpenButtons = document.querySelectorAll("[data-open-chat]");
    const chatSizeStorageKey = "research-agent-chat-size";
    let chatHistoryLoaded = false;
    const minimumChatWidth = 390;
    function chatHeightLimit() {{
      return Math.max(240, window.innerHeight - 150);
    }}
    function clamp(value, minimum, maximum) {{
      return Math.min(Math.max(value, minimum), Math.max(minimum, maximum));
    }}
    function applyChatSize(width, height, persist = true) {{
      if (!chatWidget || window.innerWidth <= 900) return;
      const nextWidth = clamp(width, minimumChatWidth, window.innerWidth - 48);
      const nextHeight = clamp(height, Math.min(620, chatHeightLimit()), chatHeightLimit());
      chatWidget.style.width = `${{Math.round(nextWidth)}}px`;
      chatWidget.style.height = `${{Math.round(nextHeight)}}px`;
      if (persist) {{
        try {{
          localStorage.setItem(chatSizeStorageKey, JSON.stringify({{width: nextWidth, height: nextHeight}}));
        }} catch (error) {{
          // The chat remains resizable when browser storage is unavailable.
        }}
      }}
    }}
    function restoreChatSize() {{
      if (!chatWidget || window.innerWidth <= 900) return;
      try {{
        const saved = JSON.parse(localStorage.getItem(chatSizeStorageKey) || "null");
        if (saved && Number.isFinite(saved.width) && Number.isFinite(saved.height)) {{
          applyChatSize(saved.width, saved.height, false);
        }}
      }} catch (error) {{
        localStorage.removeItem(chatSizeStorageKey);
      }}
    }}
    if (chatResizeHandle && chatWidget) {{
      chatResizeHandle.addEventListener("pointerdown", (event) => {{
        if (window.innerWidth <= 900) return;
        event.preventDefault();
        chatResizeHandle.setPointerCapture(event.pointerId);
        const startX = event.clientX;
        const startY = event.clientY;
        const startWidth = chatWidget.getBoundingClientRect().width;
        const startHeight = chatWidget.getBoundingClientRect().height;
        chatWidget.classList.add("is-resizing");
        const resize = (moveEvent) => {{
          applyChatSize(
            startWidth + startX - moveEvent.clientX,
            startHeight + startY - moveEvent.clientY,
            false,
          );
        }};
        const finish = () => {{
          chatResizeHandle.removeEventListener("pointermove", resize);
          chatResizeHandle.removeEventListener("pointerup", finish);
          chatResizeHandle.removeEventListener("pointercancel", finish);
          chatWidget.classList.remove("is-resizing");
          const bounds = chatWidget.getBoundingClientRect();
          applyChatSize(bounds.width, bounds.height, true);
        }};
        chatResizeHandle.addEventListener("pointermove", resize);
        chatResizeHandle.addEventListener("pointerup", finish);
        chatResizeHandle.addEventListener("pointercancel", finish);
      }});
      chatResizeHandle.addEventListener("keydown", (event) => {{
        if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
        event.preventDefault();
        const bounds = chatWidget.getBoundingClientRect();
        const step = event.shiftKey ? 48 : 16;
        const width = bounds.width + (event.key === "ArrowLeft" ? step : event.key === "ArrowRight" ? -step : 0);
        const height = bounds.height + (event.key === "ArrowUp" ? step : event.key === "ArrowDown" ? -step : 0);
        applyChatSize(width, height);
      }});
    }}
    restoreChatSize();
    window.addEventListener("resize", () => {{
      if (!chatWidget || window.innerWidth <= 900) return;
      const bounds = chatWidget.getBoundingClientRect();
      applyChatSize(bounds.width, bounds.height, false);
    }});
    function setChatOpen(open) {{
      if (!chatWidget || !chatFab) return;
      chatWidget.hidden = !open;
      chatFab.setAttribute("aria-expanded", open ? "true" : "false");
      chatFab.textContent = open ? "x" : "AI";
      chatFab.dataset.label = open ? "닫기" : "AI 채팅";
      if (open) {{
        const qaWidget = document.getElementById("qa-widget");
        const qaFab = document.getElementById("qa-fab");
        if (qaWidget) qaWidget.hidden = true;
        qaFab?.setAttribute("aria-expanded", "false");
        const textarea = questionForm?.querySelector("textarea[name='question']");
        setTimeout(() => textarea?.focus(), 0);
        chatLog.scrollTop = chatLog.scrollHeight;
        if (!chatHistoryLoaded) void loadChatHistory();
      }}
    }}
    function appendChatMessage(kind, text, meta = "") {{
      if (!chatLog || !text) return;
      const item = document.createElement("div");
      item.className = `chat-message ${{kind}}`;
      const content = document.createElement("span");
      content.textContent = text;
      item.appendChild(content);
      if (meta) {{
        const detail = document.createElement("small");
        detail.className = "chat-message-meta";
        detail.textContent = meta;
        item.appendChild(detail);
      }}
      chatLog.appendChild(item);
      chatLog.scrollTop = chatLog.scrollHeight;
    }}
    function renderChatHistory(payload) {{
      if (!chatLog || !chatSessionSelect || !payload) return;
      const sessions = Array.isArray(payload.sessions) ? payload.sessions : [];
      const activeSessionId = payload.active_session?.session_id || "";
      chatSessionSelect.replaceChildren();
      if (!sessions.length) {{
        const empty = document.createElement("option");
        empty.value = "";
        empty.textContent = "저장된 대화 없음";
        chatSessionSelect.appendChild(empty);
        chatSessionSelect.disabled = true;
      }} else {{
        sessions.forEach((session) => {{
          const option = document.createElement("option");
          option.value = session.session_id || "";
          option.textContent = session.title || "새 대화";
          option.selected = option.value === activeSessionId;
          chatSessionSelect.appendChild(option);
        }});
        chatSessionSelect.disabled = false;
      }}
      chatLog.replaceChildren();
      const messages = Array.isArray(payload.messages) ? payload.messages : [];
      if (!messages.length) {{
        appendChatMessage(
          "agent",
          "궁금한 점을 물어보세요. 현재 선택된 실험의 사용자용 산출물과 내부 기록을 기준으로 답변합니다.",
        );
      }} else {{
        messages.forEach((message) => {{
          const kind = message.role === "assistant" ? "agent" : (message.role || "system");
          appendChatMessage(kind, message.content || "", message.trial_id || "");
        }});
      }}
    }}
    async function loadChatHistory() {{
      if (chatHistoryLoaded || !chatLog) return;
      try {{
        const response = await fetch(`/api/chat/history?competition=${{encodeURIComponent(currentCompetition)}}`);
        const payload = await response.json();
        if (!response.ok || !payload.ok) {{
          appendChatMessage("system", payload.message || "이전 대화를 불러오지 못했습니다.");
          return;
        }}
        renderChatHistory(payload);
        chatHistoryLoaded = true;
      }} catch (error) {{
        appendChatMessage("system", `이전 대화를 불러오는 중 오류가 발생했습니다: ${{error}}`);
      }}
    }}
    chatFab?.addEventListener("click", () => setChatOpen(chatWidget?.hidden));
    chatClose?.addEventListener("click", () => setChatOpen(false));
    chatOpenButtons.forEach((button) => button.addEventListener("click", () => setChatOpen(true)));
    chatSessionSelect?.addEventListener("change", async () => {{
      const sessionId = chatSessionSelect.value;
      if (!sessionId) return;
      try {{
        const response = await fetch(`/api/chat/history?session_id=${{encodeURIComponent(sessionId)}}&competition=${{encodeURIComponent(currentCompetition)}}`);
        const payload = await response.json();
        if (!response.ok || !payload.ok) {{
          appendChatMessage("system", payload.message || "이전 대화를 불러오지 못했습니다.");
          return;
        }}
        renderChatHistory(payload);
      }} catch (error) {{
        appendChatMessage("system", `이전 대화를 불러오는 중 오류가 발생했습니다: ${{error}}`);
      }}
    }});
    chatNewSession?.addEventListener("click", async () => {{
      try {{
        const response = await fetch("/api/chat/session", {{method: "POST", body: new URLSearchParams({{competition: currentCompetition}})}});
        const payload = await response.json();
        if (!response.ok || !payload.ok) {{
          appendChatMessage("system", payload.message || "새 대화를 만들지 못했습니다.");
          return;
        }}
        renderChatHistory(payload);
        setChatOpen(true);
      }} catch (error) {{
        appendChatMessage("system", `새 대화를 만드는 중 오류가 발생했습니다: ${{error}}`);
      }}
    }});
    if (questionForm && chatLog) {{
      const textarea = questionForm.querySelector("textarea[name='question']");
      textarea?.addEventListener("keydown", (event) => {{
        if (event.key === "Enter" && !event.shiftKey) {{
          event.preventDefault();
          questionForm.requestSubmit();
        }}
      }});
      questionForm.addEventListener("submit", async (event) => {{
        event.preventDefault();
        const button = questionForm.querySelector("button");
        const question = (textarea?.value || "").trim();
        if (!question) {{
          setChatOpen(true);
          appendChatMessage("system", "질문을 입력해주세요.");
          return;
        }}
        setChatOpen(true);
        appendChatMessage("user", question);
        textarea.value = "";
        if (button) button.disabled = true;
        const loading = document.createElement("div");
        loading.className = "chat-loading";
        loading.textContent = "에이전트가 답변을 작성하는 중입니다...";
        chatLog.appendChild(loading);
        const busyToken = window.ResearchBusy?.begin(loading, "답변을 작성하고 있습니다…");
        chatLog.scrollTop = chatLog.scrollHeight;
        try {{
          const response = await fetch("/api/question", {{
            method: "POST",
            headers: {{"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}},
            body: new URLSearchParams({{
              question,
              session_id: chatSessionSelect?.value || "",
              competition: currentCompetition,
            }}),
          }});
          const payload = await response.json();
          loading.remove();
          if (!response.ok || !payload.ok) {{
            appendChatMessage("system", payload.message || "답변 생성에 실패했습니다.");
          }} else {{
            renderChatHistory(payload.history);
          }}
        }} catch (error) {{
          loading.remove();
          appendChatMessage("system", `요청 중 오류가 발생했습니다: ${{error}}`);
        }} finally {{
          window.ResearchBusy?.end(busyToken);
          if (button) button.disabled = false;
          textarea.focus();
        }}
      }});
    }}

    if (!window.__researchAgentQaInitialized) {{
    const qaFab = document.getElementById("qa-fab");
    const qaWidget = document.getElementById("qa-widget");
    const qaClose = document.getElementById("qa-close");
    const qaLog = document.getElementById("qa-log");
    const qaForm = document.getElementById("qa-form");
    const qaUnreadBadge = document.getElementById("qa-unread-badge");
    function renderQaUnreadCount(count) {{
      if (!qaUnreadBadge) return;
      const unread = Number(count) || 0;
      qaUnreadBadge.hidden = unread < 1;
      qaUnreadBadge.textContent = unread > 99 ? "99+" : String(unread);
      qaUnreadBadge.setAttribute("aria-label", `새 답변 ${{unread}}개`);
    }}
    async function loadQaUnreadCount() {{
      try {{
        const response = await fetch("/api/qa/unread");
        const payload = await response.json();
        if (response.ok && payload.ok) renderQaUnreadCount(payload.unread_count);
      }} catch (error) {{
        // Preserve the previous optional badge state when the refresh fails.
      }}
    }}
    function qaStatusLabel(item) {{
      return item.answer ? "답변 완료" : "답변 대기중";
    }}
    function renderQaQuestions(questions) {{
      if (!qaLog) return;
      qaLog.replaceChildren();
      if (!questions.length) {{
        const empty = document.createElement("p");
        empty.className = "empty";
        empty.textContent = "아직 보낸 질문이 없습니다.";
        qaLog.appendChild(empty);
        return;
      }}
      questions.forEach((item) => {{
        const card = document.createElement("div");
        card.className = "qa-item";
        if (item.user_name) {{
          const user = document.createElement("span");
          user.className = "qa-user";
          user.textContent = item.user_name;
          card.appendChild(user);
        }}
        const question = document.createElement("p");
        question.textContent = item.question || "";
        card.appendChild(question);
        const status = document.createElement("span");
        status.className = `qa-status ${{item.answer ? "answered" : "pending"}}`;
        status.textContent = qaStatusLabel(item);
        card.appendChild(status);
        if (item.answer) {{
          const answer = document.createElement("div");
          answer.className = "qa-answer";
          answer.textContent = item.answer;
          card.appendChild(answer);
        }}
        qaLog.appendChild(card);
      }});
    }}
    async function loadQaQuestions() {{
      if (!qaLog) return;
      try {{
        const response = await fetch("/api/qa/list");
        const payload = await response.json();
        renderQaQuestions(Array.isArray(payload.questions) ? payload.questions : []);
        renderQaUnreadCount(0);
      }} catch (error) {{
        qaLog.replaceChildren();
        const notice = document.createElement("p");
        notice.className = "empty";
        notice.textContent = `질문 목록을 불러오지 못했습니다: ${{error}}`;
        qaLog.appendChild(notice);
      }}
    }}
    function setQaOpen(open) {{
      if (!qaWidget || !qaFab) return;
      qaWidget.hidden = !open;
      qaFab.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) {{
        const chatWidget = document.getElementById("chat-widget");
        const chatFab = document.getElementById("chat-fab");
        if (chatWidget) chatWidget.hidden = true;
        if (chatFab) {{
          chatFab.setAttribute("aria-expanded", "false");
          chatFab.textContent = "AI";
        }}
        loadQaQuestions();
        setTimeout(() => qaForm?.querySelector("textarea")?.focus(), 0);
      }}
    }}
    qaFab?.addEventListener("click", () => setQaOpen(qaWidget?.hidden));
    qaClose?.addEventListener("click", () => setQaOpen(false));
    loadQaUnreadCount();
    window.setInterval(loadQaUnreadCount, 60000);
    if (qaForm) {{
      const qaTextarea = qaForm.querySelector("textarea[name='qa_question']");
      qaTextarea?.addEventListener("keydown", (event) => {{
        if (event.key === "Enter" && !event.shiftKey) {{
          event.preventDefault();
          qaForm.requestSubmit();
        }}
      }});
      qaForm.addEventListener("submit", async (event) => {{
        event.preventDefault();
        const button = qaForm.querySelector("button");
        const question = (qaTextarea?.value || "").trim();
        if (!question) return;
        if (button) button.disabled = true;
        try {{
          const response = await fetch("/api/qa/send", {{
            method: "POST",
            headers: {{"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}},
            body: new URLSearchParams({{qa_question: question}}),
          }});
          const payload = await response.json();
          if (!response.ok || !payload.ok) {{
            alert(payload.message || "질문 전송에 실패했습니다.");
          }} else {{
            qaTextarea.value = "";
            await loadQaQuestions();
          }}
        }} catch (error) {{
          alert(`질문 전송 중 오류가 발생했습니다: ${{error}}`);
        }} finally {{
          if (button) button.disabled = false;
        }}
      }});
    }}
    }}
  </script>
</body>
</html>"""


def competition_page_link(competition: str) -> str:
    url = competition_page_url(competition)
    if not url:
        return ''
    return (f'<a class="competition-page-link" href="{escape(url)}" target="_blank" rel="noopener noreferrer" '
            'title="대회 페이지를 새 탭에서 열기">대회 페이지 <span aria-hidden="true">&#8599;</span></a>')


def dashboard_design_version() -> str:
    """Keep the prior dashboard presentation available for an instant rollback."""
    return "v1" if os.environ.get("RESEARCH_AGENT_DASHBOARD_DESIGN", "v2").strip().casefold() == "v1" else "v2"


def dashboard_status_label(state: Any) -> str:
    label = str(state or "-")
    if label == "waiting_user":
        return "피드백 대기 중"
    return _experiment_state_label(label, fallback=label)


def dashboard_status_tone(state: Any) -> str:
    value = str(state or "").strip().casefold()
    if value in {"running", "진행 중", "실행 중"}:
        return "running"
    if value in {"completed", "complete", "완료"}:
        return "completed"
    if value in {"failed", "blocked", "중단", "확인 필요"}:
        return "blocked"
    if value in {"ready", "ready_first_trial", "ready_next_trial", "planned", "waiting_user", "실행 준비", "대기 중"}:
        return "ready"
    return ""


def metric_card(label: str, value: Any, *, tone: str = "") -> str:
    tone_class = f" {escape(tone)}" if tone else ""
    return f'<div class="metric{tone_class}"><div class="label">{escape(label)}</div><div class="value">{value}</div></div>'


def experiment_options(experiments: list[dict[str, Any]], selected: Any) -> str:
    selected_text = str(selected or "")
    parts = []
    for item in experiments:
        competition = str(item.get("competition") or "")
        label = f"{competition} | {item.get('topic') or '-'} | {item.get('state') or '-'}"
        chosen = " selected" if competition == selected_text else ""
        parts.append(f'<option value="{escape(competition)}"{chosen}>{escape(label)}</option>')
    return "\n".join(parts)


def pending_list(requests: list[dict[str, Any]], *, competition: str = "") -> str:
    if not requests:
        return '<p class="empty">피드백 요청이 없습니다.</p>'
    items = []
    for request in requests:
        request_id = str(request.get("request_id") or "")
        title = request.get("title") or request.get("type") or "요청"
        question = request.get("question") or request.get("message") or ""
        evidence = "".join(
            "<div class='feedback-evidence'>"
            f"<span>{escape(item.get('label') or '근거')}</span>"
            f"<strong>{escape(item.get('value') or '-')}</strong>"
            f"<small>{escape(item.get('meaning') or '')}</small>"
            "</div>"
            for item in request.get("evidence_snapshot") or []
            if isinstance(item, dict)
        )
        repeated_evidence = "".join(
            f"<li>{escape(str(item))}</li>"
            for item in request.get("evidence_summary") or []
            if str(item).strip()
        )
        policy = request.get("policy") if isinstance(request.get("policy"), dict) else {}
        policy_score = (
            "<p class='feedback-policy-score'><strong>요청 필요도</strong><br>"
            f"{escape(policy.get('score'))} / {escape(policy.get('threshold'))}"
            "<small>회차 수가 아니라 반복 근거와 사용자 판단 필요성을 기준으로 계산합니다.</small></p>"
            if policy.get("score") is not None
            else ""
        )
        options = "".join(
            "<label class='feedback-option'>"
            f"<input type='radio' name='decision' value='{escape(item.get('value') or item.get('label') or '')}' required>"
            f"<span><strong>{escape(item.get('label') or item.get('value') or '선택')}</strong>"
            f"<small>{escape(item.get('impact') or '')}</small></span>"
            "</label>"
            for item in request.get("options") or []
            if isinstance(item, dict)
        )
        execution_note = (
            "<p class='feedback-execution-note'><strong>실행 안내</strong><br>"
            f"{escape(request.get('execution_note') or '현재 버전에서는 이 답변이 외부 계산 환경을 자동 실행하지 않습니다.')}"
            "</p>"
            if request.get("execution_supported") is False
            else ""
        )
        support_context = (
            (f"<div><strong>반복 근거</strong><ul>{repeated_evidence}</ul></div>" if repeated_evidence else "")
            + policy_score
        )
        items.append(
            "<li class='feedback-request-card'>"
            f"<span class='feedback-type'>{escape(request.get('interaction_label') or '사용자 판단 요청')}</span>"
            f"<h3>{escape(title)}</h3>"
            f"<p class='feedback-problem'><strong>문제</strong><br>{escape(request.get('problem') or request.get('message') or '-')}</p>"
            f"<div class='feedback-evidence-grid'>{evidence}</div>"
            f"{support_context}"
            f"<p><strong>에이전트 해석</strong><br>{escape(request.get('interpretation') or '-')}</p>"
            f"<p><strong>에이전트 추천</strong><br>{escape(request.get('recommendation') or '-')}</p>"
            f"<p><strong>왜 사용자에게 묻나요?</strong><br>{escape(request.get('why_user_needed') or '-')}</p>"
            f"<p><strong>확인할 질문</strong><br>{escape(question)}</p>"
            f'<form method="post" action="/action">{hidden("action", "feedback")}'
            f'{hidden("competition", competition)}'
            f'{hidden("request_id", request_id)}'
            f"<div class='feedback-options'>{options}</div>"
            '<textarea name="answer" placeholder="선택 이유나 추가 정보를 입력하세요. 선택지가 없다면 여기에 답변을 입력하세요."></textarea>'
            f"<p class='feedback-default'><strong>답변이 없을 때</strong><br>{escape(request.get('default_if_no_response') or '-')}</p>"
            f"{execution_note}"
            "<button>답변 기록</button></form>"
            "</li>"
        )
    return "<ul>" + "\n".join(items) + "</ul>"


def insight_hint(existing: Any, snapshot: dict[str, Any], *, current_user: dict[str, Any] | None = None) -> str:
    trial_id = snapshot.get("current_trial") or snapshot.get("last_completed_trial") or "trial_001"
    next_trial = snapshot.get("next_trial") or _next_trial_after(str(trial_id)) or "다음"
    # latest_user_insight_record already excludes insights that finished their
    # lifecycle (superseded/completed/exhausted). If it returns nothing, the raw
    # feedback text in `existing` is stale history, not something still pending --
    # showing it here would look like an unresolved duplicate even though it was
    # already applied and closed out.
    record = latest_user_insight_record(str(snapshot.get("competition") or ""))
    if record:
        raw_text = _visible_insight_text(record, existing, current_user)
        text = "\n".join(
            [
                "이미 인사이트가 제공되었습니다",
                f": {raw_text}",
                "",
                _format_insight_plan_message(str(existing), str(next_trial), include_insight=False),
                f"- 반영 예정: {record.get('target_trial') or next_trial}",
                f"- 현재 상태: {record.get('status') or 'pending'}",
                f"- 개선축: {record.get('axis') or '해석 대기'}",
            ]
        )
        return f'<p class="hint">{escape(text)}</p>'
    return ""


def persistent_insight_notice(
    existing: Any,
    snapshot: dict[str, Any],
    *,
    current_user: dict[str, Any] | None = None,
) -> str:
    trial_id = snapshot.get("current_trial") or snapshot.get("last_completed_trial") or "trial_001"
    next_trial = snapshot.get("next_trial") or _next_trial_after(str(trial_id)) or "다음"
    # Same reasoning as insight_hint: only show this banner while the insight is
    # genuinely still open. Once it is superseded/completed/exhausted, stop
    # displaying it instead of rendering placeholder "pending"/"해석 대기" text
    # that makes an already-resolved insight look unresolved.
    from .insight_queue import queued_requests
    queued=queued_requests(str(snapshot.get('competition') or ''))
    queue_lines=['대기 요청: 앞 요청을 한 회차 적용·평가한 뒤 순서대로 반영합니다.']+[f"{index}. [{row.get('axis')}] {_visible_insight_text({**row,'raw_text':row.get('request_text') or row.get('raw_text')},'',current_user)}" for index,row in enumerate(queued,1)] if queued else []
    record = latest_user_insight_record(str(snapshot.get("competition") or ""))
    if not record:
        return notice('\n'.join(queue_lines)) if queue_lines else ""
    interpretation = record.get("interpretation") if isinstance(record.get("interpretation"), dict) else {}
    intent = (
        interpretation.get("implementation_intent")
        if isinstance(interpretation.get("implementation_intent"), dict)
        else {}
    )
    target_trial = record.get("target_trial") or next_trial
    raw_text = _visible_insight_text({**record,'raw_text':record.get('request_text') or record.get('raw_text')}, existing, current_user)
    status = str(record.get("status") or "pending")
    heading, trial_label = _insight_notice_labels(status)
    application_check = record.get("application_check") if isinstance(record.get("application_check"), dict) else {}
    applied_trial = application_check.get("trial_id") or target_trial
    verification = application_check.get("verification") if isinstance(application_check.get("verification"), dict) else {}
    result_line = ""
    if status == "applied":
        result_line = f"- 실행 반영: 확인 완료 ({applied_trial})"
    elif status == "application_mismatch":
        result_line = f"- 실행 반영: 점검 필요 ({applied_trial})"
        if verification.get("failed_rule_ids"):
            result_line += f" · 확인 항목: {', '.join(map(str, verification['failed_rule_ids']))}"
    elif status in {"pending", "planned"}:
        result_line = f"- 실행 상태: {target_trial} 실행 전"
    message = "\n".join(
        [
            f"{heading}:",
            raw_text,
            "",
            f"- 추적 ID: {record.get('insight_id') or '-'}",
            f"- 기록 회차: {record.get('source_trial_id') or '-'}",
            f"- {trial_label}: {target_trial}",
            f"- 적용 개선안: {intent.get('change') or '다음 계획 단계에서 구체화'}",
            f"- 상태: {status}",
            f"- 개선축: {record.get('axis') or '해석 대기'}",
            f"- 요청 순서: {record.get('request_index',1)}/{record.get('request_count',1)}",
            result_line,
            *queue_lines,
        ]
    )
    return notice(message)


def _insight_notice_labels(status: str) -> tuple[str, str]:
    if status == "applied":
        return "인사이트 반영 확인", "반영 회차"
    if status == "application_mismatch":
        return "인사이트 반영 점검 필요", "점검 회차"
    if status == "evaluated":
        return "인사이트 반영 진행 중", "반영 회차"
    return "인사이트 반영 예약", "반영 예정"


def _visible_insight_text(
    record: dict[str, Any],
    existing: Any,
    current_user: dict[str, Any] | None,
) -> str:
    """Return raw insight text only to its author or an administrator."""
    if not auth_enabled():
        return str(record.get("raw_text") or existing or "")
    if current_user and current_user.get("role") == "admin":
        return str(record.get("raw_text") or existing or "")
    author_id = record.get("author_user_id")
    if author_id is not None and current_user and str(author_id) == str(current_user.get("user_id")):
        return str(record.get("raw_text") or existing or "")
    return "다른 사용자가 다음 실험에 반영할 의견을 남겼습니다."


def notice(message: str) -> str:
    if not message:
        return ""
    if message.startswith("인사이트:\n") or message.startswith("인사이트 반영 "):
        body = message.split("\n", 1)[1]
        title = message.split("\n", 1)[0]
        return (
            '<section class="notice">'
            f'<strong class="notice-title">{escape(title)}</strong>'
            f'<div class="notice-body">{escape(body)}</div>'
            "</section>"
        )
    return f'<section class="notice">{escape(message)}</section>'


def answer_block(answer: str) -> str:
    return f'<div class="chat-message agent">{escape(answer)}</div>' if answer else ""


def hidden(name: str, value: str) -> str:
    return f'<input type="hidden" name="{escape(name)}" value="{escape(value)}">'


def score(value: Any) -> str:
    return "-" if value is None else str(value)


def clean(value: str) -> str:
    return str(value or "").strip()


def _load_experiments_safely() -> list[dict[str, Any]]:
    global _experiments_cache
    with _experiments_cache_lock:
        if _experiments_cache is not None:
            loaded_at, cached = _experiments_cache
            if time.monotonic() - loaded_at < _EXPERIMENTS_CACHE_TTL_SECONDS:
                return [dict(item) for item in cached]
    with _experiments_load_lock:
        with _experiments_cache_lock:
            if _experiments_cache is not None:
                loaded_at, cached = _experiments_cache
                if time.monotonic() - loaded_at < _EXPERIMENTS_CACHE_TTL_SECONDS:
                    return [dict(item) for item in cached]
            generation = _experiments_cache_generation
        try:
            experiments = list(load_catalog_experiments())
        except Exception:
            return []
        with _experiments_cache_lock:
            if generation == _experiments_cache_generation:
                _experiments_cache = (time.monotonic(), experiments)
        return [dict(item) for item in experiments]


def _invalidate_experiments_cache() -> None:
    global _experiments_cache, _experiments_cache_generation
    with _experiments_cache_lock:
        _experiments_cache = None
        _experiments_cache_generation += 1


def _warm_web_caches() -> None:
    experiments = _load_experiments_safely()
    _warm_catalog_dashboard_state(experiments)


def _warm_catalog_dashboard_state(
    experiments: list[dict[str, Any]],
    *,
    priority_competitions: list[str] | None = None,
) -> None:
    global _dashboard_warmup_running
    available = [str(item.get("competition") or "") for item in experiments]
    ordered: list[str] = []
    for competition in list(priority_competitions or []) + available:
        if competition and competition in available and competition not in ordered:
            ordered.append(competition)
    if not ordered:
        return
    with _dashboard_warmup_lock:
        if _dashboard_warmup_running:
            return
        now = time.monotonic()
        ordered = [item for item in ordered[:4] if now - _dashboard_warmup_last.get(item, float('-inf')) >= _APP_STATE_CACHE_IDLE_TTL_SECONDS]
        if not ordered:
            return
        _dashboard_warmup_running = True

    def warm_dashboard_views() -> None:
        global _dashboard_warmup_running
        # Run sequentially to avoid an EFS read burst while the catalog remains responsive.
        try:
            for competition in ordered:
                with _dashboard_warmup_lock:
                    _dashboard_warmup_last[competition] = time.monotonic()
                try:
                    app_state(competition=competition)
                    _cached_trial_table_data(competition)
                except Exception:
                    continue
        finally:
            with _dashboard_warmup_lock:
                _dashboard_warmup_running = False

    thread = threading.Thread(
        target=warm_dashboard_views,
        name="dashboard-state-warmup",
        daemon=True,
    )
    try:
        thread.start()
    except Exception:
        with _dashboard_warmup_lock:
            _dashboard_warmup_running = False
        # Optional warming must not make a catalog request fail.


def _registered_competition_ids() -> set[str]:
    return {
        str(item.get("competition") or "")
        for item in _load_experiments_safely()
        if item.get("competition")
    }


def _is_admin(user: dict[str, Any] | None) -> bool:
    return bool(user and user.get("role") == "admin")


def experiment_access_notice(
    can_edit: bool,
    assignment: str | None,
    competition: str,
    user: dict[str, Any] | None,
) -> str:
    if not auth_enabled() or _is_admin(user):
        return ""
    if can_edit:
        return '<section class="access-banner owner"><strong>내 실험</strong><span>실행, 채팅, 피드백을 사용할 수 있습니다.</span></section>'
    assigned_text = escape(assignment or "선택 전")
    return (
        '<section class="access-banner readonly"><strong>읽기 전용</strong>'
        f'<span>내 실험은 {assigned_text}입니다. 이 실험에서는 결과, 코드, 산출물만 확인할 수 있습니다.</span></section>'
    )


def catalog_design_version() -> str:
    """The catalog can be rolled back without removing the V1 renderer."""
    return "v1" if os.environ.get("RESEARCH_AGENT_CATALOG_DESIGN", "v2").strip().casefold() == "v1" else "v2"


def render_experiment_catalog(
    experiments: list[dict[str, Any]],
    user: dict[str, Any],
    store: LocalAuthStore,
    *,
    message: str = "",
    force_tutorial: bool = False,
    new_experiment_settings: dict[str, Any] | None = None,
    notice_token: str = "",
) -> str:
    if catalog_design_version() == "v1":
        return render_experiment_catalog_v1(
            experiments, user, store, message=message, force_tutorial=force_tutorial, notice_token=notice_token
        )
    return render_experiment_catalog_v2(
        experiments,
        user,
        store,
        message=message,
        force_tutorial=force_tutorial,
        new_experiment_settings=new_experiment_settings,
        notice_token=notice_token,
    )


def render_experiment_catalog_v1(
    experiments: list[dict[str, Any]],
    user: dict[str, Any],
    store: LocalAuthStore,
    *,
    message: str = "",
    force_tutorial: bool = False,
    notice_token: str = "",
) -> str:
    catalog = store.catalog_snapshot(int(user["user_id"]), EXPERIMENT_CATALOG_TUTORIAL_ID)
    assignments = catalog.get("assignments", []) if user.get("role") != "admin" else []
    assigned_ids = {str(item["competition"]) for item in assignments}
    assigned = next(iter(assigned_ids), None)
    show_tutorial = force_tutorial or not catalog["tutorial_completed"]
    owners = catalog["experiment_assignments"]
    experiment_topics = {
        str(item.get("competition") or ""): str(item.get("topic") or "제목 없음")
        for item in experiments
    }
    registered_users = [item for item in catalog["users"] if item.get("role") == "user"]
    empty_user_item = '<li class="empty">아직 가입한 사용자가 없습니다.</li>'
    user_items = "".join(
        '<li class="registered-user">'
        f'<strong>{escape(item.get("name") or "-")}</strong>'
        f'<span>사용 중: {escape(experiment_topics.get(str(item.get("competition") or ""), "실험 선택 전"))}</span>'
        '</li>'
        for item in registered_users
    )
    users_panel = (
        '<section class="panel registered-users" id="registered-users-panel" aria-labelledby="registered-users-title">'
        '<div class="registered-users-head">'
        '<h2 id="registered-users-title">등록된 사용자</h2>'
        f'<span>{len(registered_users)}명</span></div>'
        f'<ul class="registered-user-list">{user_items or empty_user_item}</ul>'
        '</section>'
    )
    cards = []
    for item in experiments:
        competition = str(item.get("competition") or "")
        members = owners.get(competition, [])
        owner_label = ", ".join(str(member.get("name") or "-") for member in members) or "사용자 없음"
        is_mine = competition in assigned_ids
        mine_label = '<span class="mine-label">내 실험</span>' if is_mine else ""
        claim = ""
        if user.get("role") != "admin" and not is_mine:
            claim = (
                '<form method="post" action="/assign-experiment">'
                f'{hidden("competition", competition)}'
                '<button type="submit">내 실험에 추가</button></form>'
            )
        cards.append(
            '<article class="experiment-card">'
            f'<a class="experiment-card-open" href="/?{urlencode({"competition": competition})}" aria-label="{escape(item.get("topic") or competition)} 실험 열기"></a>'
            '<div class="experiment-card-main"><div class="experiment-card-tags">'
            f'<span class="status-pill">{escape(_experiment_state_label(item.get("state")))}</span>'
            f"{mine_label}"
            '</div>'
            f'<h2>{escape(item.get("topic") or competition)}</h2>'
            '</div>'
            f'<dl><div><dt>사용 중인 사용자</dt><dd>{escape(owner_label)}</dd></div></dl>'
            '<div class="experiment-card-actions">'
            f'{claim}'
            '</div></article>'
        )
    empty = '<p class="empty">등록된 실험이 없습니다. 운영자가 먼저 실험을 등록해야 합니다.</p>'
    return page(
        title="실험 목록",
        body=f"""
        <main class="dashboard-shell catalog-shell">
          <div class="catalog-topbar"><a class="back-button" href="/" aria-label="이전 화면" title="이전 화면">&#8592;</a></div>
          <header class="app-header compact-header">
            <div><p class="eyebrow">Experiments</p><h1>실험 목록</h1><p class="subtitle">결과는 모두 볼 수 있고, 선택한 내 실험에서만 실행·채팅·피드백을 사용할 수 있습니다.</p></div>
            <nav class="dashboard-actions">{user_session_controls(user)}<a href="/admin/access">실험 관리</a><a href="/">대시보드</a>{notice_bell(notice_token) if notice_token else ''}</nav>
          </header>
          {catalog_tutorial_links()}
          {notice(message)}
          {users_panel}
          {('<section class="access-banner readonly"><strong>실험을 선택해주세요</strong><span>최초 선택 후 변경은 운영자만 할 수 있습니다.</span></section>' if not assigned and user.get('role') != 'admin' else '')}
          <section class="experiment-grid" id="experiment-catalog-grid">{''.join(cards) if cards else empty}</section>
          {qa_widget() if user else ''}
          {experiment_catalog_tutorial() if show_tutorial else ''}
          {notice_inbox() if notice_token else ''}
        </main>
        """,
    )


def _catalog_state_tone(state: Any) -> str:
    value = str(state or "").strip().casefold()
    if value == "running":
        return "running"
    if value in {"completed", "waiting_user"}:
        return "review"
    if value == "failed":
        return "stopped"
    return "ready"


def _user_initial(name: str) -> str:
    return name[:1].upper() if name else "-"


def render_experiment_catalog_v2(
    experiments: list[dict[str, Any]],
    user: dict[str, Any],
    store: LocalAuthStore,
    *,
    message: str = "",
    force_tutorial: bool = False,
    new_experiment_settings: dict[str, Any] | None = None,
    notice_token: str = "",
) -> str:
    catalog = store.catalog_snapshot(int(user["user_id"]), EXPERIMENT_CATALOG_TUTORIAL_ID)
    assignments = catalog.get("assignments", []) if user.get("role") != "admin" else []
    assigned_ids = {str(item["competition"]) for item in assignments}
    show_tutorial = force_tutorial or not catalog["tutorial_completed"]
    owners = catalog["experiment_assignments"]
    registered_users = [item for item in catalog["users"] if item.get("role") == "user"]

    user_items = []
    for item in registered_users:
        name = str(item.get("name") or "-")
        count = len(item.get("competitions") or [])
        state = f"{count}개 사용 중" if count else "실험 선택 전"
        user_items.append(
            '<li class="catalog-v2-user">'
            f'<span class="catalog-v2-avatar">{escape(_user_initial(name))}</span>'
            f'<span><strong>{escape(name)}</strong><small>{escape(state)}</small></span></li>'
        )
    users_panel = (
        '<section class="catalog-v2-users" id="registered-users-panel" aria-labelledby="registered-users-title">'
        f'<h2 id="registered-users-title">등록된 사용자 <span>{len(registered_users)}명</span></h2>'
        f'<ul>{"".join(user_items) or empty_catalog_user_item()}</ul>'
        '</section>'
    )

    rows = []
    experiment_topics: dict[str, str] = {}
    for item in experiments:
        competition = str(item.get("competition") or "")
        topic = str(item.get("topic") or competition or "제목 없음")
        experiment_topics[competition] = topic
        members = owners.get(competition, [])
        owner_name = ", ".join(str(member.get("name") or "-") for member in members) or "사용자 없음"
        label = _experiment_state_label(item.get("state"))
        tone = _catalog_state_tone(item.get("state"))
        is_mine = competition in assigned_ids
        mine_label = '<span class="catalog-v2-mine">내 실험</span>' if is_mine else ""
        claim = ""
        if user.get("role") != "admin" and not is_mine:
            claim = (
                '<form method="post" action="/assign-experiment" class="catalog-v2-claim">'
                f'{hidden("competition", competition)}<button type="submit">내 실험에 추가</button></form>'
            )
        elif user.get("role") != "admin":
            claim = (
                '<form method="post" action="/unassign-experiment" class="catalog-v2-claim">'
                f'{hidden("competition", competition)}<button type="submit" class="secondary">사용 안 하기</button></form>'
            )
        rows.append(
            f'<article class="catalog-v2-row {tone}">'
            f'<a class="catalog-v2-open" href="/?{urlencode({"competition": competition})}" aria-label="{escape(topic)} 실험 열기"></a>'
            f'<span class="catalog-v2-state-dot {tone}" aria-hidden="true"></span>'
            '<div class="catalog-v2-experiment">'
            f'<div><span class="catalog-v2-state {tone}">{escape(label)}</span>'
            f'{mine_label}</div>'
            f'<h2>{escape(topic)}</h2>'
            f'<p>{escape("실험 설정과 결과를 확인하고 다음 시도를 이어갈 수 있습니다.")}</p></div>'
            '<dl class="catalog-v2-owner"><dt>현재 사용자</dt>'
            f'<dd><span class="catalog-v2-avatar small">{escape(_user_initial(owner_name))}</span>{escape(owner_name)}</dd></dl>'
            '<dl class="catalog-v2-latest"><dt>현재 상태</dt>'
            f'<dd>{escape(label)}</dd></dl>{claim}</article>'
        )
    activities = []
    recorded_competitions: set[str] = set()
    for event in catalog.get("activities", []):
        competition = str(event.get("competition") or "")
        topic = experiment_topics.get(competition)
        if not topic:
            continue
        recorded_competitions.add(competition)
        actor_name = str(event.get("actor_name") or "사용자")
        activities.append(
            '<li><span class="catalog-v2-activity-dot registered"></span>'
            f'<div><strong>{escape(actor_name)}님</strong><p>{escape(topic)} 실험을 등록했습니다.</p></div></li>'
        )

    # Registrations made before event logging began do not have an author record.
    # They were created by the pilot operator, so keep the activity panel useful
    # while new registrations use their actual creator name above.
    for item in experiments:
        if len(activities) >= 4:
            break
        competition = str(item.get("competition") or "")
        if not competition or competition in recorded_competitions:
            continue
        topic = experiment_topics.get(competition, competition)
        activities.append(
            '<li><span class="catalog-v2-activity-dot registered"></span>'
            f'<div><strong>운영자님</strong><p>{escape(topic)} 실험을 등록했습니다.</p></div></li>'
        )

    activity_is_empty = not activities
    activity_markup = (
        "".join(activities)
        if activities
        else '<li class="catalog-v2-activity-empty">아직 기록할 활동이 없습니다. 실험을 등록하면 이곳에 표시됩니다.</li>'
    )
    empty = '<p class="empty">등록된 실험이 없습니다. 실험 등록 버튼으로 첫 실험을 만들어주세요.</p>'
    new_experiment_modal = f'''<div class="modal-backdrop" id="new-experiment-modal" {"" if new_experiment_settings else "hidden"}>
      <section class="modal modal-large" role="dialog" aria-modal="true" aria-labelledby="new-experiment-title">
        <div class="modal-head"><div><p class="eyebrow">New Experiment</p><h2 id="new-experiment-title">새 실험 등록</h2></div><button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button></div>
        <p class="registration-note">등록은 작업공간과 데이터 요구사항을 준비하고 실험을 선택하는 단계입니다. trial_001은 자동으로 실행되지 않습니다.</p>
        {new_experiment_panel(new_experiment_settings, action_url="/manage/experiment", success_path="/experiments")}
      </section>
    </div>'''
    return page(
        title="실험 목록",
        body=f"""
        <main class="catalog-v2-shell">
          <aside class="catalog-v2-sidebar" aria-label="주요 메뉴">
            <a class="catalog-v2-logo-mark" href="/experiments" aria-label="Research Agent">RA</a>
            <nav>
              {my_experiments_sidebar_menu(user)}
              {announcements_sidebar_menu()}
              <a class="active" href="/experiments" title="실험 목록"><span aria-hidden="true">&#9776;</span><b>실험 목록</b></a>
              <a href="/admin/access" title="실험 관리"><span aria-hidden="true">&#9881;</span><b>실험 관리</b></a>
            </nav>
          </aside>
          <section class="catalog-v2-main">
            <header class="catalog-v2-header{' notice-catalog-header' if notice_token else ''}">
              <a class="catalog-v2-brand" href="/experiments"><span aria-hidden="true"></span><strong>Research Agent</strong></a>
              <nav class="catalog-v2-actions">{user_session_controls(user)}</nav>
              {notice_bell(notice_token) if notice_token else ''}
            </header>
            <div class="catalog-v2-content">
              <header class="catalog-v2-intro">
                <div>
                  <p class="eyebrow">Experiments</p>
                  <h1>실험 목록</h1>
                  <p>결과는 모두 볼 수 있고, 선택한 내 실험에서만 실행·채팅·피드백을 사용할 수 있습니다.</p>
                  {catalog_tutorial_links()}
                </div>
                <button type="button" class="catalog-v2-add-experiment" data-open-modal="new-experiment-modal">실험 등록</button>
              </header>
              {notice(message)}
              {users_panel}
              {('<section class="access-banner readonly"><strong>아직 사용 중인 실험이 없습니다</strong><span>실험을 내 실험에 추가하면 실행, 채팅, 피드백을 이용할 수 있습니다. 여러 실험을 함께 사용할 수 있습니다.</span></section>' if not assignments and user.get('role') != 'admin' else '')}
              <div class="catalog-v2-layout{' catalog-v2-layout--quiet' if activity_is_empty else ''}">
                <section class="catalog-v2-listing">
                  <div class="catalog-v2-list" id="experiment-catalog-grid">{''.join(rows) if rows else empty}</div>
                </section>
                <aside class="catalog-v2-activity"{' data-activity-empty="true"' if activity_is_empty else ''}><div><h2>최근 활동</h2>{'' if activity_is_empty else '<a href="/experiments">전체 보기</a>'}</div><ul>{activity_markup}</ul></aside>
              </div>
            </div>
            {qa_widget() if user else ''}
            {new_experiment_modal}
            {experiment_catalog_tutorial() if show_tutorial else ''}
            {notice_inbox() if notice_token else ''}
          </section>
        </main>
        """,
    )


def empty_catalog_user_item() -> str:
    return '<li class="empty">아직 가입한 사용자가 없습니다.</li>'


def tutorial_help_link(path: str, screen: str) -> str:
    return (
        f'<a class="tutorial-help-link" href="{escape(path)}" aria-label="{escape(screen)} 화면 안내">'
        '<span class="tutorial-help-icon" aria-hidden="true">?</span> 화면 안내</a>'
    )


def catalog_tutorial_links() -> str:
    return (
        '<div class="tutorial-entry-links" role="group" aria-label="실험 시작 도움말">'
        '<a class="tutorial-example-link" href="/examples/titanic/walkthrough">'
        '<span aria-hidden="true">🧪</span> 첫 실험 따라하기</a>'
        + tutorial_help_link("/experiments?tutorial=1", "실험 목록")
        + '</div><p><a href="/examples/titanic">완료된 실험 예제 보기</a></p>'
    )


def experiment_catalog_tutorial() -> str:
    return _render_experiment_tutorial("catalog", EXPERIMENT_CATALOG_TUTORIAL_ID, """
            { target: "#theme-toggle", title: "화면 모드를 바꿀 수 있어요", description: "강조된 화면 모드 버튼을 눌러 라이트 모드와 다크 모드를 전환해보세요." },
            { target: "#experiment-catalog-grid", title: "실험을 골라 들어가세요", description: "실험 카드를 누르면 해당 실험의 결과와 산출물을 확인할 수 있습니다." },
            { target: "#registered-users-panel", title: "누가 어떤 실험을 쓰는지 확인하세요", description: "현재 사용 중인 사용자와 실험을 이 목록에서 바로 볼 수 있습니다." },
            { target: "#qa-fab", title: "운영자에게 바로 문의하세요", description: "사용 후기, 버그 제보, 이용 질문은 운영자 Q&A로 남겨주세요." },
    """)


def experiment_dashboard_tutorial(*, can_edit: bool) -> str:
    editor_steps = """
            { target: "#experiment-control-button", title: "실험은 여기에서 시작합니다", description: "실행 횟수를 정한 뒤 시작하세요. 일반 계정은 하루 5회까지만 실행할 수 있습니다." },
            { target: "#experiment-insight-button", title: "다음 실험에 반영할 내용을 남기세요", description: "다음 실험 인사이트에 적은 내용은 현재 trial을 바꾸지 않고 다음 계획 단계에 반영됩니다." },
            { target: "#chat-fab", title: "에이전트와 자유롭게 대화하세요", description: "오른쪽 아래 채팅은 RAG 문서 기반 답변을 하는 챗봇입니다. 실험에 관해 자유롭게 대화해보세요." },
    """ if can_edit else """
            { target: "#experiment-dashboard-actions", title: "이 실험은 읽기 전용입니다", description: "다른 사용자의 실험은 결과와 산출물만 확인할 수 있습니다. 실행과 채팅은 내 실험에서만 사용할 수 있습니다." },
    """
    return _render_experiment_tutorial("dashboard", EXPERIMENT_DASHBOARD_TUTORIAL_ID, """
            { target: "#theme-toggle", title: "화면 모드를 바꿀 수 있어요", description: "강조된 화면 모드 버튼을 눌러 라이트 모드와 다크 모드를 전환해보세요." },
            { target: "#experiment-summary", title: "현재 상태를 먼저 확인하세요", description: "진행 상태, 현재 회차, 최근 결과와 남은 실행 횟수를 이곳에서 확인합니다." },
            { target: "#trial-list-panel", title: "Trial별 결과와 산출물을 비교하세요", description: "각 회차의 점수, 코드와 생성된 산출물을 열어볼 수 있습니다." },
    """ + editor_steps + """
            { target: "#qa-fab", title: "운영자에게 문의하세요", description: "사용 후기, 오류 제보, 이용 질문은 운영자 Q&A로 남기면 답변을 받을 수 있습니다." },
    """)


def _render_experiment_tutorial(tour: str, tutorial_id: str, steps: str) -> str:
    return f"""
      <div id="{tour}-tour" class="catalog-tour" role="dialog" aria-modal="true" aria-labelledby="{tour}-tour-title" hidden>
        <div class="catalog-tour-blocker" id="{tour}-tour-blocker" aria-hidden="true" hidden></div>
        <div class="catalog-tour-spotlight" id="{tour}-tour-spotlight"></div>
        <section class="catalog-tour-card" id="{tour}-tour-card">
          <p class="catalog-tour-step" id="{tour}-tour-step"></p>
          <h2 id="{tour}-tour-title"></h2>
          <p id="{tour}-tour-description"></p>
          <div class="catalog-tour-actions">
            <button type="button" class="catalog-tour-skip" id="{tour}-tour-skip">건너뛰기</button>
            <div class="catalog-tour-navigation">
              <button type="button" class="catalog-tour-previous" id="{tour}-tour-previous" disabled>이전</button>
              <button type="button" id="{tour}-tour-next">다음</button>
            </div>
          </div>
        </section>
      </div>
      <script>
        (() => {{
          const root = document.getElementById("{tour}-tour");
          const get = part => document.getElementById("{tour}-tour-" + part);
          const blocker = get("blocker");
          const spotlight = get("spotlight");
          const card = get("card");
          const previous = get("previous");
          const next = get("next");
          const skip = get("skip");
          const theme = document.getElementById("theme-toggle");
          const steps = [
{steps}          ];
          let index = 0;
          let frame = 0;
          const layoutObserver = new ResizeObserver(schedulePlace);

          function schedulePlace() {{
            if (frame) return;
            frame = requestAnimationFrame(() => {{
              frame = 0;
              place();
            }});
          }}

          function place() {{
            const target = document.querySelector(steps[index].target);
            if (!target) return;
            const rect = target.getBoundingClientRect();
            const inset = 6;
            spotlight.style.top = `${{Math.max(8, rect.top - inset)}}px`;
            spotlight.style.left = `${{Math.max(8, rect.left - inset)}}px`;
            spotlight.style.width = `${{Math.min(window.innerWidth - 16, rect.width + inset * 2)}}px`;
            spotlight.style.height = `${{Math.min(window.innerHeight - 16, rect.height + inset * 2)}}px`;
            if (!blocker.hidden) {{
              const {{left, top, right, bottom}} = rect;
              blocker.style.clipPath = `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0,
                ${{left}}px ${{top}}px, ${{right}}px ${{top}}px, ${{right}}px ${{bottom}}px,
                ${{left}}px ${{bottom}}px, ${{left}}px ${{top}}px)`;
            }}
            const cardHeight = card.offsetHeight || 180;
            const preferBelow = rect.bottom + 16 + cardHeight <= window.innerHeight - 8;
            const preferredTop = preferBelow ? rect.bottom + 16 : rect.top - cardHeight - 16;
            const top = Math.max(8, Math.min(window.innerHeight - cardHeight - 8, preferredTop));
            const left = Math.max(16, Math.min(window.innerWidth - card.offsetWidth - 16, rect.left));
            card.style.top = `${{top}}px`;
            card.style.left = `${{left}}px`;
          }}

          function render() {{
            const step = steps[index];
            const interactive = Boolean(theme && step.target === "#theme-toggle");
            get("step").textContent = `${{index + 1}} / ${{steps.length}}`;
            get("title").textContent = step.title;
            get("description").textContent = step.description;
            previous.disabled = index === 0;
            next.textContent = index === steps.length - 1 ? "완료" : "다음";
            root.toggleAttribute("data-interactive", interactive);
            root.setAttribute("aria-modal", String(!interactive));
            blocker.hidden = !interactive;
            const target = document.querySelector(step.target);
            if (target) {{
              const rect = target.getBoundingClientRect();
              if ((interactive && rect.top < 0) || rect.bottom <= 0 || rect.top >= window.innerHeight - 72) {{
                target.scrollIntoView({{block: "start", inline: "nearest", behavior: "instant"}});
              }}
            }}
            place();
            if (!root.contains(document.activeElement) || (document.activeElement === previous && previous.disabled)) {{
              (interactive ? theme : next).focus({{preventScroll: true}});
            }}
          }}

          function handleTab(event) {{
            if (event.key !== "Tab") return;
            const buttons = [skip, previous, next].filter(button => !button.disabled);
            if (!blocker.hidden) buttons.unshift(theme);
            const current = buttons.indexOf(document.activeElement);
            const offset = event.shiftKey ? -1 : 1;
            const destination = current < 0 ? (event.shiftKey ? buttons.length - 1 : 0)
              : (current + offset + buttons.length) % buttons.length;
            event.preventDefault();
            buttons[destination].focus({{preventScroll: true}});
          }}

          function finish() {{
            document.removeEventListener("keydown", handleTab);
            window.removeEventListener("resize", schedulePlace);
            window.removeEventListener("scroll", schedulePlace);
            layoutObserver.disconnect();
            cancelAnimationFrame(frame);
            root.remove();
            fetch("/api/tutorial/complete", {{
              method: "POST",
              headers: {{"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}},
              body: new URLSearchParams({{tutorial_id: "{tutorial_id}"}}),
            }}).catch(() => undefined);
          }}

          previous.addEventListener("click", () => {{
            index -= 1;
            render();
          }});
          next.addEventListener("click", () => {{
            if (index === steps.length - 1) {{ finish(); return; }}
            index += 1;
            render();
          }});
          skip.addEventListener("click", finish);
          function start() {{
            // Later markup includes the notice styles that change the catalog header layout.
            root.hidden = false;
            render();
            if (theme?.parentElement) layoutObserver.observe(theme.parentElement);
            layoutObserver.observe(card);
            document.addEventListener("keydown", handleTab);
            window.addEventListener("resize", schedulePlace);
            window.addEventListener("scroll", schedulePlace, {{passive: true}});
          }}
          if (document.readyState === "loading") {{
            document.addEventListener("DOMContentLoaded", start, {{once: true}});
          }} else {{
            start();
          }}
        }})();
      </script>
    """


def _experiment_state_label(state: Any, *, fallback: str = "상태 미확인") -> str:
    labels = {
        "waiting_user": "실행 준비",
        "ready": "실행 준비",
        "ready_first_trial": "첫 실험 대기 중",
        "ready_next_trial": "다음 실험 대기 중",
        "needs_data": "데이터 준비 필요",
        "needs_review": "설정 확인 필요",
        "blocked": "실험 중단",
        "running": "실행 중",
        "completed": "완료",
        "failed": "확인 필요",
    }
    value = str(state or "").strip().lower()
    return labels.get(value, fallback)


def render_access_admin(
    experiments: list[dict[str, Any]],
    users: list[dict[str, Any]],
    *,
    current_user: dict[str, Any],
    message: str = "",
) -> str:
    is_admin = _is_admin(current_user)
    normal_users = [item for item in users if item.get("role") == "user"]
    rows = []
    for user in normal_users:
        current = str(user.get("competition") or "")
        options = ['<option value="">배정 없음</option>']
        for experiment in experiments:
            competition = str(experiment.get("competition") or "")
            selected = " selected" if competition == current else ""
            options.append(f'<option value="{escape(competition)}"{selected}>{escape(competition)} · {escape(experiment.get("topic") or "-")}</option>')
        assignment_control = (
            '<form method="post" action="/admin/assignment" class="assignment-form">'
            + hidden("user_id", str(user["user_id"]))
            + '<select name="competition" aria-label="배정할 실험">' + ''.join(options) + '</select>'
            + '<button type="submit">저장</button></form>'
            if is_admin
            else "-"
        )
        rows.append(
            '<tr><td><strong>' + escape(user.get("name") or "-") + '</strong></td>'
            '<td>' + (escape(current) if current else '<span class="muted">배정 없음</span>') + '</td>'
            '<td>' + assignment_control + '</td></tr>'
        )
    experiment_rows = []
    by_competition: dict[str, list[dict[str, Any]]] = {}
    for user in normal_users:
        for assignment in user.get("competitions") or []:
            by_competition.setdefault(str(assignment.get("competition") or ""), []).append(user)
    for experiment in experiments:
        competition = str(experiment.get("competition") or "")
        owners = by_competition.get(competition, [])
        can_delete = is_admin or (
            len(owners) == 1 and str(owners[0].get("user_id")) == str(current_user.get("user_id") or "")
        )
        topic = str(experiment.get("topic") or competition)
        delete_control = (
            '<form method="post" action="/manage/delete-experiment" class="assignment-form">'
            + hidden("competition", competition)
            + f'<input name="confirm_text" aria-label="{escape(topic)} 삭제 확인" placeholder="{escape(topic)} 지우기">'
            + '<button type="submit" class="danger">삭제</button></form>'
            if can_delete
            else '<span class="muted">삭제 권한 없음</span>'
        )
        experiment_rows.append(
            f'<tr><td>{escape(competition)}</td><td>{escape(experiment.get("topic") or "-")}</td>'
            f'<td>{escape(", ".join(str(owner.get("name") or "-") for owner in owners) or "사용자 없음")}</td><td>{delete_control}</td></tr>'
        )
    user_table_rows = "".join(rows) or '<tr><td colspan="3">가입한 사용자가 없습니다.</td></tr>'
    user_section = (
        '<section class="panel"><div class="panel-head"><div><h2>사용자 목록</h2>'
        '<p>선택한 실험을 추가합니다. 배정 없음을 저장하면 모든 사용 실험을 해제합니다.</p></div></div>'
        '<div class="table-wrap"><table><thead><tr><th>사용자</th><th>현재 실험</th><th>배정 관리</th></tr></thead>'
        f'<tbody>{user_table_rows}</tbody></table></div></section>'
        if is_admin
        else ""
    )
    return page(
        title="실험 관리",
        body=f"""
        <main class="catalog-v2-shell access-admin-shell">
          <aside class="catalog-v2-sidebar" aria-label="주요 메뉴">
            <a class="catalog-v2-logo-mark" href="/experiments" aria-label="Research Agent">RA</a>
            <nav>
              {my_experiments_sidebar_menu(current_user)}
              {announcements_sidebar_menu()}
              <a href="/experiments" title="실험 목록"><span aria-hidden="true">&#9776;</span><b>실험 목록</b></a>
              <a class="active" href="/admin/access" title="실험 관리"><span aria-hidden="true">&#9881;</span><b>실험 관리</b></a>
            </nav>
          </aside>
          <section class="catalog-v2-main">
          <header class="catalog-v2-header">
            <a class="catalog-v2-brand" href="/experiments"><span aria-hidden="true"></span><strong>Research Agent</strong></a>
            <nav class="dashboard-actions catalog-v2-actions" aria-label="실험 관리 작업">{user_session_controls(current_user)}</nav>
          </header>
          <div class="catalog-v2-content dashboard-shell access-admin-content">
          <header class="app-header compact-header"><div><p class="eyebrow">Experiments</p><h1>{"사용자 및 실험 관리" if is_admin else "실험 관리"}</h1><p class="subtitle">사용자 배정과 등록된 실험을 확인하고 정리할 수 있습니다.</p></div></header>
          {notice(message)}
          {user_section}
          <section class="panel"><div class="panel-head"><div><h2>실험 목록</h2><p>운영자는 모든 실험을 삭제할 수 있습니다. 일반 사용자는 본인만 사용하는 실험만 삭제할 수 있습니다.</p></div></div><div class="table-wrap"><table><thead><tr><th>실험 ID</th><th>주제</th><th>현재 사용자</th><th>관리</th></tr></thead><tbody>{''.join(experiment_rows) or '<tr><td colspan="4">등록된 실험이 없습니다.</td></tr>'}</tbody></table></div></section>
          </div>
          </section>
        </main>
        """,
    )


def _operator_reply_token(session_token: str) -> str:
    return hmac.digest(session_token.encode(), b"operator-qa-reply", "sha256").hex()


def _account_form_token(session_token: str, purpose: str) -> str:
    return hmac.digest(session_token.encode(), f"account-{purpose}".encode(), "sha256").hex()


def _account_form_verified(data: dict[str, list[str]], session_token: str, purpose: str) -> bool:
    value = (data.get("csrf") or [""])[0]
    return bool(session_token and value.isascii() and secrets.compare_digest(
        value, _account_form_token(session_token, purpose),
    ))


def _operator_run_statuses() -> list[dict[str, str]]:
    runs = []
    for experiment in _load_experiments_safely():
        competition = str(experiment.get("competition") or "")
        if not competition:
            continue
        try:
            # The worker PID belongs to another container on AWS.
            if aws_deployment_mode():
                loop = load_json(competition_loop_state_path(competition))
                if loop.get("competition") not in (None, "", competition):
                    continue
                if loop.get("status") == "failed" and _loop_failure_is_stale(loop, competition):
                    continue
            else:
                loop = _current_loop_state(competition)
            status = str(loop.get("status") or "").casefold()
        except (OSError, ValueError, TypeError, AttributeError):
            loop = {}
            status = "unknown"
        if status in {"starting", "running", "resuming"}:
            tone = "active"
            detail = {"starting": "실행 준비 중", "running": "실행 중", "resuming": "재개 중"}[status]
        elif status == "failed":
            tone = "error"
            detail = str(loop.get("error") or "실행 오류")
        elif status == "unknown":
            tone = "unknown"
            detail = "실행 상태를 불러오지 못했습니다."
        else:
            continue
        trial = loop.get("current_trial") or loop.get("next_trial")
        runs.append({
            "competition": competition,
            "topic": str(experiment.get("topic") or competition),
            "tone": tone,
            "description": f"{trial} · {detail}" if trial else detail,
        })
    return runs


def _render_operator_page(user: dict[str, Any], content: str) -> str:
    return page(title="운영자 메뉴", body=f"""
      <main class="catalog-v2-shell">
        <aside class="catalog-v2-sidebar" aria-label="주요 메뉴">
          <a class="catalog-v2-logo-mark" href="/experiments" aria-label="Research Agent">RA</a>
          <nav>{my_experiments_sidebar_menu(user)}{announcements_sidebar_menu()}
            <a href="/experiments" title="실험 목록"><span aria-hidden="true">&#9776;</span><b>실험 목록</b></a>
            <a href="/admin/access" title="실험 관리"><span aria-hidden="true">&#9881;</span><b>실험 관리</b></a>
          </nav>
        </aside>
        <section class="catalog-v2-main">
          <header class="catalog-v2-header">
            <a class="catalog-v2-brand" href="/experiments"><span aria-hidden="true"></span><strong>Research Agent</strong></a>
            <nav class="dashboard-actions catalog-v2-actions" aria-label="계정 메뉴">{user_session_controls(user)}</nav>
          </header>
          <div class="catalog-v2-content dashboard-shell">{content}</div>
        </section>
      </main>
    """)


def user_session_controls(user: dict[str, Any] | None) -> str:
    if not user:
        return ""
    role = "운영자" if user.get("role") == "admin" else "사용자"
    operator_link = '<a href="/admin/operator">운영자 메뉴</a>' if _is_admin(user) else ""
    recovery_link = '<a href="/account/recovery-settings">계정 복구 설정</a>' if user.get("role") == "user" else ""
    return (
        '<button type="button" class="theme-toggle" id="theme-toggle" aria-label="다크 모드로 전환" title="다크 모드로 전환" aria-pressed="false"><span class="theme-toggle-icon theme-toggle-sun" aria-hidden="true">☀</span><span class="theme-toggle-icon theme-toggle-moon" aria-hidden="true">☾</span><span class="theme-toggle-thumb" aria-hidden="true"></span></button>'
        f'<span class="user-chip">{escape(user.get("name") or "-")} · {role}</span>'
        f"{operator_link}"
        f"{recovery_link}"
        '<form method="post" action="/logout" class="logout-form">'
        '<button type="submit">로그아웃</button>'
        "</form>"
    )


def announcements_sidebar_menu(*, active: bool = False) -> str:
    return f'<a href="/announcements" title="공지사항" class="{"active" if active else ""}"><span aria-hidden="true">&#9432;</span><b>공지사항</b></a>'


def render_announcements_page(posts, user, *, post=None, editor=False, query='') -> str:
    admin = bool(user and user.get('role') == 'admin')
    content = notice_content(posts, admin=admin, post=post, editor=editor, query=query)
    return page(title='공지사항', body=f'''<style>{NOTICE_CSS}</style><main class="catalog-v2-shell">
      <aside class="catalog-v2-sidebar" aria-label="주요 메뉴"><a class="catalog-v2-logo-mark" href="/experiments" aria-label="Research Agent">RA</a><nav>{my_experiments_sidebar_menu(user)}{announcements_sidebar_menu(active=True)}<a href="/experiments" title="실험 목록"><span aria-hidden="true">&#9776;</span><b>실험 목록</b></a><a href="/admin/access" title="실험 관리"><span aria-hidden="true">&#9881;</span><b>실험 관리</b></a></nav></aside>
      <section class="catalog-v2-main"><header class="catalog-v2-header"><a class="catalog-v2-brand" href="/experiments"><span aria-hidden="true"></span><strong>Research Agent</strong></a><nav class="catalog-v2-actions">{user_session_controls(user)}</nav></header><div class="catalog-v2-content">{content}</div></section></main><script>{NOTICE_JS}</script>''')


def my_experiments_sidebar_menu(user: dict[str, Any] | None, *, active: bool = False) -> str:
    """Render a compact experiment picker instead of guessing one active experiment."""
    if not user or user.get("role") == "admin" or user.get("user_id") is None:
        return (
            f'<a class="{"active" if active else ""}" href="/" title="내 실험">'
            '<span aria-hidden="true">&#8962;</span><b>내 실험</b></a>'
        )
    assignments = initialize_local_auth().assignments_for_user(int(user["user_id"]))
    if not assignments:
        return (
            f'<a class="{"active" if active else ""}" href="/experiments" title="내 실험">'
            '<span aria-hidden="true">&#8962;</span><b>내 실험</b></a>'
        )
    items = "".join(
        f'<a href="/?{urlencode({"competition": item["competition"]})}">{escape(item["competition"])}</a>'
        for item in assignments
    )
    return (
        f'<details class="my-experiments-menu{" active" if active else ""}">'
        '<summary title="내 실험 선택"><span aria-hidden="true">&#8962;</span><b>내 실험</b></summary>'
        f'<div><strong>내 실험</strong>{items}</div></details>'
    )


def admin_settings_link(user: dict[str, Any] | None) -> str:
    if auth_enabled() and (not user or user.get("role") != "admin"):
        return ""
    return '<a href="/settings">API 키 변경</a>'


def admin_access_link(user: dict[str, Any] | None) -> str:
    return '<a href="/admin/access">사용자·실험 관리</a>' if _is_admin(user) else ""


def render_login_page(
    *,
    name: str = "",
    error: str = "",
    created: bool = False,
    next_path: str = "/experiments",
) -> str:
    next_path = _safe_next_path(next_path)
    signup_href = "/signup" if next_path == "/experiments" else "/signup?" + urlencode({"next": next_path})
    notice_html = (
        '<div class="auth-notice success">계정을 만들었습니다. 로그인해주세요.</div>'
        if created
        else ""
    )
    return _auth_page(
        title="로그인",
        heading="다시 만나서 반가워요",
        description="이름과 비밀번호를 입력해 로그인하세요.",
        notice_html=notice_html,
        error=error,
        form=f"""
          <form method="post" action="/login" class="auth-form">
            {hidden("next", next_path)}
            <label for="login-name">이름</label>
            <input id="login-name" name="name" value="{escape(name)}" autocomplete="username" required autofocus>
            <label for="login-password">비밀번호</label>
            <input id="login-password" name="password" type="password" autocomplete="current-password" required>
            <button type="submit">로그인</button>
          </form>
          <p class="auth-switch">처음 오셨나요? <a href="{escape(signup_href)}">계정 만들기</a></p>
          <p class="auth-switch"><a href="/account/recover">비밀번호를 잊으셨나요?</a></p>
        """,
    )


def _render_recovery_settings(token: str, *, error: str = "", saved: bool = False) -> str:
    return _auth_page(
        title="계정 복구 설정",
        heading="계정 복구 설정",
        description="비밀번호를 잊었을 때 사용할 답변을 등록하세요. 다른 사람이 추측하기 어려운 문구를 사용하세요.",
        error=error,
        notice_html='<div class="auth-notice success">복구 답변을 저장했어요.</div>' if saved else "",
        form=f"""
          <form method="post" action="/account/recovery-settings" class="auth-form">
            {hidden("csrf", _account_form_token(token, "settings"))}
            <label for="recovery-current">현재 비밀번호</label>
            <input id="recovery-current" type="password" name="current_password" autocomplete="current-password" maxlength="128" required>
            <label for="recovery-answer">{_RECOVERY_QUESTION}</label>
            <input id="recovery-answer" type="password" name="answer" autocomplete="off" minlength="12" maxlength="128" required>
            <p class="field-help">비밀번호와 다른 문구를 12자 이상 입력하세요.</p>
            <button type="submit">복구 답변 저장</button>
          </form>
          <p class="auth-switch"><a href="/experiments">실험 목록으로</a></p>
        """,
    )


def _render_recovery_form(temporary: bool, *, token: str, error: str = "", name: str = "") -> str:
    identification = "" if temporary else f"""
      <label for="recovery-name">로그인 이름</label>
      <input id="recovery-name" name="name" value="{escape(name)}" autocomplete="username" maxlength="32" required>
      <label for="recovery-answer">{_RECOVERY_QUESTION}</label>
      <input id="recovery-answer" type="password" name="answer" autocomplete="off" minlength="12" maxlength="128" required>
    """
    action = "/account/reset" if temporary else "/account/recover"
    return _auth_page(
        title="새 비밀번호 설정",
        heading="새 비밀번호 설정",
        description=(
            "새 비밀번호를 설정하면 실험 목록이 열려요."
            if temporary else "미리 등록한 복구 답변을 입력하세요. 등록하지 않았다면 운영자에게 임시 비밀번호를 요청하세요."
        ),
        error=error,
        form=f"""
          <form method="post" action="{action}" class="auth-form">
            {hidden("csrf", _account_form_token(token, "reset" if temporary else "answer"))}
            {identification}
            <label for="recovery-password">새 비밀번호</label>
            <input id="recovery-password" type="password" name="password" autocomplete="new-password" minlength="6" maxlength="128" required>
            <label for="recovery-confirm">새 비밀번호 확인</label>
            <input id="recovery-confirm" type="password" name="password_confirm" autocomplete="new-password" minlength="6" maxlength="128" required>
            <button type="submit">새 비밀번호 저장</button>
          </form>
          <p class="auth-switch"><a href="/login">로그인으로</a></p>
        """,
    )


def render_signup_page(*, name: str = "", error: str = "", next_path: str = "/experiments") -> str:
    next_path = _safe_next_path(next_path)
    login_href = "/login" if next_path == "/experiments" else "/login?" + urlencode({"next": next_path})
    return _auth_page(
        title="계정 만들기",
        heading="실험에 참여하기",
        description="이름과 비밀번호만으로 계정을 만들 수 있습니다.",
        error=error,
        form=f"""
          <form method="post" action="/signup" class="auth-form">
            {hidden("next", next_path)}
            <label for="signup-name">이름</label>
            <input id="signup-name" name="name" value="{escape(name)}" autocomplete="username" minlength="2" maxlength="32" required autofocus>
            <p class="field-help">로그인할 때 사용할 고유한 이름입니다.</p>
            <label for="signup-password">비밀번호</label>
            <input id="signup-password" name="password" type="password" autocomplete="new-password" minlength="6" maxlength="128" required>
            <p class="field-help">6자 이상 입력해주세요.</p>
            <label for="signup-password-confirm">비밀번호 확인</label>
            <input id="signup-password-confirm" name="password_confirm" type="password" autocomplete="new-password" minlength="6" maxlength="128" required>
            <button type="submit">계정 만들기</button>
          </form>
          <p class="auth-switch">이미 계정이 있나요? <a href="{escape(login_href)}">로그인</a></p>
        """,
    )


def render_access_denied_page(description: str = "API 키와 사용자 배정 설정은 운영자 계정에서만 변경할 수 있습니다.") -> str:
    return _auth_page(
        title="접근 권한 없음",
        heading="운영자 전용 설정입니다",
        description=description,
        form='<p class="auth-switch"><a href="/">대시보드로 돌아가기</a></p>',
    )


def _auth_page(
    *,
    title: str,
    heading: str,
    description: str,
    form: str,
    error: str = "",
    notice_html: str = "",
) -> str:
    error_html = f'<div class="auth-notice error" role="alert">{escape(error)}</div>' if error else ""
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)} · Research Agent</title>
  <style>
    :root {{ --bg: #f2f5f4; --panel: #fff; --ink: #17221f; --muted: #66736f; --line: #d8e0dd; --accent: #0f766e; --accent-dark: #0b5f59; --warm: #d9a441; --danger: #a63737; }}
    * {{ box-sizing: border-box; }}
    body {{ min-height: 100vh; margin: 0; display: grid; place-items: center; padding: 24px; background: var(--bg); color: var(--ink); font-family: Arial, "Malgun Gothic", sans-serif; }}
    .auth-shell {{ width: min(100%, 420px); }}
    .brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 18px; font-weight: 800; font-size: 18px; }}
    .brand-mark {{ width: 30px; height: 30px; display: grid; place-items: center; border-radius: 6px; background: var(--accent); color: #fff; font-size: 14px; }}
    .auth-panel {{ border: 1px solid var(--line); border-top: 4px solid var(--warm); border-radius: 8px; padding: 28px; background: var(--panel); box-shadow: 0 18px 50px rgba(23,34,31,.08); }}
    h1 {{ margin: 0; font-size: 25px; line-height: 1.25; }}
    .description {{ margin: 9px 0 22px; color: var(--muted); line-height: 1.55; }}
    .auth-form {{ display: grid; gap: 9px; }}
    label {{ margin-top: 5px; font-size: 13px; font-weight: 700; }}
    input {{ width: 100%; border: 1px solid var(--line); border-radius: 6px; padding: 12px; color: var(--ink); background: #fff; font: 15px Arial, "Malgun Gothic", sans-serif; }}
    input:focus {{ outline: 3px solid rgba(15,118,110,.14); border-color: var(--accent); }}
    button {{ min-height: 44px; margin-top: 11px; border: 0; border-radius: 6px; padding: 11px 14px; background: var(--accent); color: #fff; font-size: 15px; font-weight: 800; cursor: pointer; }}
    button:hover {{ background: var(--accent-dark); }}
    .field-help {{ margin: -4px 0 1px; color: var(--muted); font-size: 12px; line-height: 1.4; }}
    .auth-switch {{ margin: 20px 0 0; border-top: 1px solid var(--line); padding-top: 17px; text-align: center; color: var(--muted); font-size: 14px; }}
    a {{ color: var(--accent); font-weight: 700; text-decoration: none; }}
    .auth-notice {{ margin-bottom: 16px; border-radius: 6px; padding: 11px 12px; font-size: 14px; line-height: 1.45; }}
    .auth-notice.error {{ border: 1px solid #e4b8b8; background: #fff1f1; color: var(--danger); }}
    .auth-notice.success {{ border: 1px solid #afd9cd; background: #ebf8f4; color: var(--accent-dark); }}
    @media (max-width: 520px) {{ body {{ padding: 16px; }} .auth-panel {{ padding: 22px 18px; }} }}
  </style>
</head>
<body>
  <main class="auth-shell">
    <div class="brand"><span class="brand-mark">RA</span><span>Research Agent</span></div>
    <section class="auth-panel">
      <h1>{escape(heading)}</h1>
      <p class="description">{escape(description)}</p>
      {notice_html}
      {error_html}
      {form}
    </section>
  </main>
</body>
</html>"""


def _safe_next_path(value: str) -> str:
    path, _, query = str(value or "").partition("?")
    if re.fullmatch(r"/announcements(?:/[0-9a-f]{32})?", path):
        if query and all(32 < ord(char) < 127 and char not in "#\\" for char in query):
            return f"{path}?{query}"
        return path
    return "/experiments"


def _session_cookie(token: str, *, name: str = AUTH_COOKIE, path: str = "/") -> http.cookies.Morsel:
    cookie = http.cookies.SimpleCookie()
    cookie[name] = token
    cookie[name]["path"] = path
    cookie[name]["httponly"] = True
    cookie[name]["samesite"] = "Lax"
    if os.environ.get("RESEARCH_AGENT_COOKIE_SECURE", "").strip().casefold() in {"1", "true", "yes", "on"}:
        cookie[name]["secure"] = True
    return cookie[name]


def _recovery_cookie(token: str) -> http.cookies.Morsel:
    cookie = _session_cookie(token, name=_RESET_COOKIE, path="/account/reset")
    cookie["samesite"] = "Strict"
    cookie["max-age"] = RESET_SESSION_TTL_SECONDS if token else 0
    return cookie


def _expired_session_cookie() -> http.cookies.Morsel:
    cookie = http.cookies.SimpleCookie()
    cookie[AUTH_COOKIE] = ""
    cookie[AUTH_COOKIE]["path"] = "/"
    cookie[AUTH_COOKIE]["httponly"] = True
    cookie[AUTH_COOKIE]["samesite"] = "Lax"
    cookie[AUTH_COOKIE]["max-age"] = 0
    return cookie[AUTH_COOKIE]


def escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _next_trial_after(trial_id: str) -> str | None:
    prefix, _, number = trial_id.rpartition("_")
    try:
        return f"{prefix}_{int(number) + 1:03d}"
    except ValueError:
        return None


def _legacy_running_competitions(ecs, cluster: str) -> frozenset[str]:
    # The previous web revision may have launched workers during rollout.
    managed = _execution_queue.managed_task_ids() if _execution_queue else set()
    pending = set()
    tasks = {}
    for item in _load_experiments_safely():
        competition = str(item.get("competition") or "")
        if not competition:
            continue
        path = competition_loop_state_path(competition)
        state = load_json(path)
        if state.get("status") not in {"starting", "running", "resuming"}:
            continue
        task_id = str(state.get("ecs_task_id") or "")
        if task_id and task_id not in managed:
            tasks[task_id] = competition
        elif not task_id and state.get("phase") == "waiting_for_ecs":
            try:
                recent = time.time() - path.stat().st_mtime < 120
            except FileNotFoundError:
                recent = False
            if recent:
                pending.add(competition)
    ids = list(tasks)
    for start in range(0, len(ids), 100):
        response = ecs.describe_tasks(cluster=cluster, tasks=ids[start:start + 100])
        for task in response.get("tasks", []):
            task_id = task["taskArn"].rsplit("/", 1)[-1]
            if task["lastStatus"] != "STOPPED" and task_id in tasks:
                pending.add(tasks[task_id])
    return frozenset(pending)


def main() -> int:
    global _execution_queue
    store = initialize_local_auth()
    if aws_deployment_mode() and store is not None:
        _execution_queue = ExecutionQueue(store)
        threading.Thread(
            target=dispatch_forever, args=(_execution_queue, _legacy_running_competitions),
            name="execution-queue", daemon=True,
        ).start()
    threading.Thread(target=_warm_web_caches, name="web-cache-warmup", daemon=True).start()
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), ResearchAgentHandler)
    print(f"Research Agent web app listening on port {port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
