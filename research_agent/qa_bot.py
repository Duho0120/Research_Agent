"""Two-way Q&A: a student's question goes to Discord via a bot, and the
developer's Discord *reply* to that exact message comes back into the app.

This replaces qa_notify.py's one-way Incoming Webhook for the live feature,
but qa_notify.py is left untouched -- reverting to the one-way version, if
this one ever needs to be rolled back, is just swapping the import in
web_app.py back, nothing here needs to be undone.

Two-way requires a Discord Bot (not just a webhook) because only a bot
token can *read* channel history; an Incoming Webhook can only post.
Config (bot token + channel id) is set once at build time by the developer
via installer/qa_bot_config.json (gitignored) -- never something a student
types in, same reasoning as qa_notify.py's webhook URL.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .paths import bundled_resource_dir, project_root

_CONFIG_RELATIVE_PATH = "installer/qa_bot_config.json"
_API_BASE = "https://discord.com/api/v10"
_REQUEST_TIMEOUT = 10

# ThreadingHTTPServer runs each request on its own thread within one
# process, so a plain in-process lock is enough to make qa_questions.json's
# read-modify-write cycle (send_question, poll_replies) atomic across
# concurrent requests -- e.g. two browser tabs, or a send racing a poll.
_QUESTIONS_LOCK = threading.Lock()

# Discord's own hard cap; a question longer than this is rejected with a
# generic 400 otherwise, which read like a bug rather than "too long".
_DISCORD_MESSAGE_LIMIT = 2000

# A student mashing the send button (or a leaked bot token being abused --
# see the design review this followed) shouldn't be able to flood the
# developer's one Discord channel unbounded.
_THROTTLE_WINDOW_SECONDS = 300
_THROTTLE_MAX_QUESTIONS = 5

# How far back poll_replies() is willing to page through channel history
# looking for a reply -- bounds worst-case API calls per poll instead of
# scanning unboundedly as the channel fills up with other students' Q&A.
_POLL_PAGE_LIMIT = 100
_POLL_MAX_PAGES = 5


def _config() -> dict[str, str] | None:
    path = bundled_resource_dir() / _CONFIG_RELATIVE_PATH
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    token = str(data.get("token") or "").strip()
    channel_id = str(data.get("channel_id") or "").strip()
    if not (token and channel_id):
        return None
    return {"token": token, "channel_id": channel_id}


def is_configured() -> bool:
    return _config() is not None


def _questions_path() -> Path:
    return project_root() / "qa_questions.json"


def _load_questions() -> list[dict[str, Any]]:
    path = _questions_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def _save_questions(questions: list[dict[str, Any]]) -> None:
    path = _questions_path()
    # Write-then-rename, not a direct write_text: a crash or power loss
    # mid-write would otherwise leave a half-written file that
    # _load_questions() can only recover from by discarding it (invalid
    # JSON -> treated as empty), silently losing every question in it.
    # os.replace is atomic on both Windows and POSIX.
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def list_questions() -> list[dict[str, Any]]:
    return sorted(_load_questions(), key=lambda item: str(item.get("sent_at") or ""), reverse=True)


def answer_question(question_id: str, answer: str) -> str:
    """Save a web answer for the question's existing in-app inbox."""
    answer = answer.strip()
    if not 1 <= len(answer) <= _DISCORD_MESSAGE_LIMIT:
        return "답변은 1자 이상 2,000자 이하로 작성해주세요."
    with _QUESTIONS_LOCK:
        questions = _load_questions()
        for record in questions:
            if record.get("question_id") != question_id:
                continue
            if record.get("answer"):
                return "이미 답변이 등록된 문의입니다."
            record["answer"] = answer
            record["answered_at"] = datetime.now(timezone.utc).isoformat()
            _save_questions(questions)
            return "답변을 등록했습니다."
    return "문의를 찾을 수 없습니다."


def _discord_request(method: str, path: str, config: dict[str, str], body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"{_API_BASE}{path}",
        data=data,
        headers={
            "Authorization": f"Bot {config['token']}",
            "Content-Type": "application/json",
            "User-Agent": "ResearchAgentQA/1.0",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def _is_throttled(questions: list[dict[str, Any]]) -> bool:
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_THROTTLE_WINDOW_SECONDS)
    recent = 0
    for record in questions:
        try:
            sent_at = datetime.fromisoformat(str(record.get("sent_at") or ""))
        except ValueError:
            continue
        if sent_at >= cutoff:
            recent += 1
    return recent >= _THROTTLE_MAX_QUESTIONS


def _message_prefix(user_name: str = "") -> str:
    """Keep operator Q&A tied to the sender, not to an experiment."""
    label = user_name.strip() or os.environ.get("RESEARCH_AGENT_USER_LABEL", "").strip()
    return f"**[{label or '사용자'}]**\n"


def send_question(
    question: str,
    *,
    user_id: int | None = None,
    user_name: str = "",
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        return {"ok": False, "message": "질문을 입력해주세요."}
    prefix = _message_prefix(user_name)
    max_question_length = _DISCORD_MESSAGE_LIMIT - len(prefix)
    if len(question) > max_question_length:
        return {"ok": False, "message": f"질문이 너무 깁니다 ({max_question_length}자 이하로 줄여주세요)."}
    config = _config()
    if not config:
        return {"ok": False, "message": "Q&A 기능이 아직 설정되지 않았습니다."}

    with _QUESTIONS_LOCK:
        if _is_throttled(_load_questions()):
            minutes = _THROTTLE_WINDOW_SECONDS // 60
            return {"ok": False, "message": f"너무 잦은 질문입니다. {minutes}분 정도 후 다시 시도해주세요."}

    try:
        posted = _discord_request(
            "POST",
            f"/channels/{config['channel_id']}/messages",
            config,
            {"content": f"{prefix}{question}"},
        )
    except Exception as exc:  # noqa: BLE001 - report to the caller, never crash the request thread
        return {"ok": False, "message": f"질문 전송에 실패했습니다: {exc}"}

    message_id = str(posted.get("id") or "")
    if not message_id:
        # Sent, but with no id there is nothing poll_replies() can ever
        # match a reply against -- reporting success here would strand the
        # student on a permanent "답변 대기중" with no way to know why.
        return {"ok": False, "message": "질문은 전송됐지만 추적 ID를 받지 못해 답장을 찾을 수 없습니다. 다시 시도해주세요."}

    record = {
        "question_id": str(uuid.uuid4()),
        "discord_message_id": message_id,
        "question": question,
        "sent_at": str(posted.get("timestamp") or ""),
        "answer": None,
        "answered_at": None,
        "user_id": user_id,
        "user_name": user_name,
    }
    with _QUESTIONS_LOCK:
        questions = _load_questions()
        questions.append(record)
        _save_questions(questions)
    return {"ok": True, "message": "질문을 보냈습니다.", "question": record}


def _fetch_messages_after(config: dict[str, str], after_id: str) -> list[dict[str, Any]]:
    """Pages forward from after_id (exclusive) up to _POLL_MAX_PAGES pages,
    so a busy channel full of other students' Q&A can't push a reply past
    a single 100-message window and make it silently unmatchable.
    """
    collected: list[dict[str, Any]] = []
    cursor = after_id
    for _ in range(_POLL_MAX_PAGES):
        page = _discord_request(
            "GET",
            f"/channels/{config['channel_id']}/messages?after={cursor}&limit={_POLL_PAGE_LIMIT}",
            config,
        )
        if not isinstance(page, list) or not page:
            break
        collected.extend(page)
        cursor = str(max(int(message["id"]) for message in page))
        if len(page) < _POLL_PAGE_LIMIT:
            break
    return collected


def poll_replies() -> dict[str, Any]:
    """Fetch recent channel messages and match Discord replies back to the
    local question they were a reply to. Called each time the panel opens,
    not on a background timer -- see the design discussion this followed.
    """
    config = _config()
    if not config:
        return {"ok": False, "message": "Q&A 기능이 아직 설정되지 않았습니다."}

    with _QUESTIONS_LOCK:
        questions = _load_questions()
    pending = [q for q in questions if q.get("discord_message_id") and not q.get("answer")]
    if not pending:
        return {"ok": True, "updated": 0}
    pending_ids = {q["discord_message_id"] for q in pending}
    # A reply can only ever come after its own question was posted, so
    # starting the scan there (instead of the channel's absolute start)
    # keeps every poll bounded regardless of how old the channel gets.
    oldest_pending_id = str(min(int(q["discord_message_id"]) for q in pending))

    try:
        messages = _fetch_messages_after(config, oldest_pending_id)
    except Exception as exc:  # noqa: BLE001 - report to the caller, never crash the request thread
        return {"ok": False, "message": f"답변을 불러오지 못했습니다: {exc}"}

    replies_by_target = {}
    for message in messages:
        reference = message.get("message_reference") or {}
        target_id = str(reference.get("message_id") or "")
        if target_id in pending_ids:
            replies_by_target[target_id] = message

    if not replies_by_target:
        return {"ok": True, "updated": 0}

    with _QUESTIONS_LOCK:
        # Reload rather than reuse the copy read above: a concurrent
        # send_question() may have appended a new question while the
        # (slow, unlocked) Discord fetch above was in flight, and saving
        # the stale list here would silently drop it.
        questions = _load_questions()
        updated = 0
        for record in questions:
            reply = replies_by_target.get(record.get("discord_message_id"))
            if reply is None or record.get("answer"):
                continue
            record["answer"] = str(reply.get("content") or "")
            record["answered_at"] = str(reply.get("timestamp") or "")
            updated += 1
        if updated:
            _save_questions(questions)
    return {"ok": True, "updated": updated}
