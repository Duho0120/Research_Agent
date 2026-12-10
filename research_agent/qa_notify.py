"""Sends a student's question straight to the developer, not the dashboard.

The destination is a single Discord webhook the developer owns (set once at
build time via installer/qa_webhook_url.txt, gitignored -- never something a
student types in, unlike the per-student keys in local_credentials.py).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .paths import bundled_resource_dir

_WEBHOOK_RELATIVE_PATH = "installer/qa_webhook_url.txt"


def webhook_url() -> str | None:
    path = bundled_resource_dir() / _WEBHOOK_RELATIVE_PATH
    if not path.exists():
        return None
    value = path.read_text(encoding="utf-8").strip()
    return value or None


def send_question(question: str, *, competition: str) -> dict[str, Any]:
    question = question.strip()
    if not question:
        return {"ok": False, "message": "질문을 입력해주세요."}
    url = webhook_url()
    if not url:
        return {"ok": False, "message": "Q&A 기능이 아직 설정되지 않았습니다."}
    body = json.dumps({"content": f"**[{competition or '-'}]**\n{question}"}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        # Discord's edge rejects the default "Python-urllib/x.y" UA with a
        # bare 403, with no other indication of what went wrong.
        headers={"Content-Type": "application/json", "User-Agent": "ResearchAgentQA/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        return {"ok": False, "message": f"질문 전송에 실패했습니다: {exc}"}
    return {"ok": True, "message": "질문을 보냈습니다."}
