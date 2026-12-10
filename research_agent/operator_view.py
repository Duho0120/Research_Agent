from __future__ import annotations

from html import escape
from typing import Any
from urllib.parse import urlencode


def render_operator_content(
    view: str,
    *,
    message: str = "",
    runs: list[dict[str, Any]],
    users: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    reply_token: str,
    issue_token: str = "",
) -> str:
    links = []
    for key, label in (("runs", "실행 현황"), ("users", "유저 목록"), ("qa", "Q&A")):
        current = ' aria-current="page"' if key == view else ""
        if key == "qa" and view == "qa":
            label += f' ({sum(not item.get("answer") for item in questions)}건 미답변)'
        links.append(f'<a href="/admin/operator?view={key}"{current}>{escape(label)}</a>')
    if view == "users":
        operating_accounts = []
        registered_users = []
        for user in users:
            if user.get("role") == "admin" or user["name"] in {"테스트", "test01"}:
                operating_accounts.append(user)
            else:
                registered_users.append(user)
        content = _user_group(
            "운영용 계정", operating_accounts, "등록된 운영용 계정이 없습니다.", issue_token
        ) + _user_group("유저 목록", registered_users, "등록된 일반 유저가 없습니다.", issue_token)
    elif view == "qa":
        entries = "".join(
            _question(item, reply_token)
            for item in sorted(questions, key=lambda item: bool(item.get("answer")))
        ) or '<p>등록된 문의가 없습니다.</p>'
        content = f'<section class="panel"><h2>Q&amp;A 문의함</h2>{entries}</section>'
    else:
        content = (
            '<div class="operator-runs">'
            + _run_group(runs, "active", "실행 중", "실행 중인 실험이 없습니다.")
            + _run_group(runs, "error", "최근 오류", "오류가 발생한 실험이 없습니다.")
            + '</div>'
        )
        if any(item["tone"] == "unknown" for item in runs):
            content += _run_group(runs, "unknown", "상태 확인 실패", "")
    feedback = f'<p role="status">{escape(message)}</p>' if message else ""
    return (
        _OPERATOR_CSS
        + '<div class="operator-content"><h1>운영자 메뉴</h1>'
        + f'<nav class="operator-nav" aria-label="운영 기능">{"".join(links)}</nav>'
        + feedback + content + '</div>'
    )


def _user_group(title: str, users: list[dict[str, Any]], empty: str, issue_token: str) -> str:
    rows = "".join(
        f'<tr><th scope="row">{escape(str(user["name"]))}</th><td>{_issue_control(user, issue_token)}</td></tr>'
        for user in users
    ) or f'<tr><td colspan="2">{escape(empty)}</td></tr>'
    return (
        f'<section class="panel"><h2>{escape(title)}</h2>'
        '<table><thead><tr><th scope="col">유저 이름</th><th scope="col">계정 복구</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></section>'
    )


def _issue_control(user: dict[str, Any], token: str) -> str:
    if user.get("role") != "user":
        return "—"
    name = escape(str(user["name"]))
    return (
        '<details><summary>임시 비밀번호 발급</summary>'
        '<form method="post" action="/admin/operator/temporary-password">'
        f'<input type="hidden" name="user_id" value="{int(user["user_id"])}">'
        f'<input type="hidden" name="csrf" value="{escape(token)}">'
        f'<button type="submit">{name} 계정에 발급</button></form></details>'
    )


def _run_group(runs: list[dict[str, Any]], tone: str, label: str, empty: str) -> str:
    rows = []
    for run in runs:
        if run["tone"] != tone:
            continue
        href = "/?" + urlencode({"competition": run["competition"]})
        rows.append(
            f'<details><summary><strong>{escape(run["topic"])}</strong>'
            f'<span>{escape(run["description"])}</span></summary>'
            f'<p><a href="{escape(href)}">실험 대시보드 열기</a></p></details>'
        )
    body = "".join(rows) or f'<p>{escape(empty)}</p>'
    return (
        f'<section class="panel"><h2 class="operator-status {tone}">'
        f'<span aria-hidden="true"></span>{label} {len(rows)}</h2>{body}</section>'
    )


def _question(item: dict[str, Any], token: str) -> str:
    answer = str(item.get("answer") or "")
    if answer:
        response = f'<h3>등록된 답변</h3><p class="operator-message">{escape(answer)}</p>'
    else:
        question_id = escape(str(item.get("question_id") or ""))
        response = (
            '<form class="operator-reply" method="post" action="/admin/operator/reply">'
            f'<input type="hidden" name="reply_token" value="{escape(token)}">'
            f'<input type="hidden" name="question_id" value="{question_id}">'
            '<label>답변 작성<textarea name="answer" rows="3" required maxlength="2000"></textarea></label>'
            '<button type="submit">답변 보내기</button></form>'
        )
    question = str(item.get("question") or "")
    title = question.splitlines()[0] if question else "문의"
    if len(title) > 80:
        title = title[:79] + "…"
    name = str(item.get("user_name") or "사용자")
    status = "답변 완료" if answer else "미답변"
    return (
        f'<details><summary><strong>{escape(title)}</strong><span>{escape(name)} · {status}</span></summary>'
        f'<p class="operator-message">{escape(question)}</p>{response}</details>'
    )


_OPERATOR_CSS = """
<style>
.operator-content { display:grid; gap:14px; }
.operator-content h1,.operator-content h2,.operator-content h3 { margin:0; }
.operator-nav { display:flex; gap:8px; flex-wrap:wrap; }
.operator-nav a { padding:8px 12px; border:1px solid var(--line); border-radius:7px; }
.operator-nav [aria-current] { background:#dcefe8; color:#086358; border-color:currentColor; }
.operator-runs { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
.operator-content .panel { display:grid; gap:12px; align-content:start; min-width:0; }
.operator-content details { border-top:1px solid var(--line); padding-top:8px; min-width:0; }
.operator-content summary { cursor:pointer; overflow-wrap:anywhere; }
.operator-content summary span { display:block; color:var(--muted); }
.operator-content table { width:100%; table-layout:fixed; }
.operator-content :is(th,td) { white-space:normal; overflow-wrap:anywhere; text-align:start; }
.operator-content .operator-status { justify-self:start; display:inline-flex; gap:8px;
  align-items:center; border-radius:999px; padding:5px 11px; font-size:14px; }
.operator-status span { width:8px; height:8px; border-radius:50%; background:currentColor;
  box-shadow:0 0 0 3px var(--operator-halo); }
.operator-status.active { color:#146536; background:#dcf5e4; --operator-halo:#b4e9c7; }
.operator-status.error { color:#a52d24; background:#ffe7e2; --operator-halo:#f7c5bd; }
.operator-status.unknown { color:#755205; background:#fff1ce; --operator-halo:#e8d294; }
html[data-theme="dark"] .operator-nav [aria-current] { background:#1c3c37; color:#8de0cc; }
html[data-theme="dark"] .operator-status.active { color:#93e8b1; background:#153e2c; --operator-halo:#285941; }
html[data-theme="dark"] .operator-status.error { color:#ff9f96; background:#472525; --operator-halo:#69403e; }
html[data-theme="dark"] .operator-status.unknown { color:#ffe18d; background:#493813; --operator-halo:#6e5627; }
.operator-reply,.operator-reply label { display:grid; gap:8px; }
.operator-reply textarea { width:100%; resize:vertical; }
.operator-reply button { justify-self:start; }
.operator-message { white-space:pre-wrap; overflow-wrap:anywhere; }
@media (max-width:640px) { .operator-runs { grid-template-columns:1fr; } }
</style>
"""
