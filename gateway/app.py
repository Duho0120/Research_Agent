"""Login gateway + reverse proxy in front of per-user research-agent tasks.

Cognito Hosted UI -> authorization code -> session cookie, same as Phase 1.
Phase 2 adds what that phase deliberately deferred: every request other
than this gateway's own reserved paths (login/logout/health/the key-entry
settings page) is proxied through to that signed-in user's own isolated
ECS task (orchestrator.py), launched on demand if none is running yet.
research_agent/web_app.py itself needed no multi-tenancy changes for this
-- see orchestrator.py's module docstring for why.

Pure standard library, matching research_agent/web_app.py's own style, so
this stays a small, independently deployable image with only boto3 (already
a dependency for Secrets Manager) added for orchestrator.py.
"""

from __future__ import annotations

import base64
import http.cookies
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import boto3
from botocore.exceptions import ClientError

try:
    # Deployed as a standalone script (python app.py, see gateway/Dockerfile) --
    # orchestrator.py sits right next to it, and there is no package context
    # for a relative import to resolve against.
    import orchestrator
except ImportError:
    # Imported as gateway.app (tests/test_gateway.py), where app.py's own
    # directory is not necessarily on sys.path.
    from gateway import orchestrator


SESSION_COOKIE = "research_agent_session"
SESSION_TTL_SECONDS = 24 * 60 * 60

# form field name -> (Secrets Manager name suffix, display label). The
# secret's full name is research-agent/<cognito-sub>/<suffix>, matching the
# research-agent/<user-id>/... convention already used for the per-user
# ECS task secrets in deploy/aws/task-definition.research-agent.example.json.
SECRET_FIELDS: list[tuple[str, str, str]] = [
    ("openai_api_key", "openai", "OpenAI API Key"),
    ("kaggle_username", "kaggle-username", "Kaggle Username"),
    ("kaggle_key", "kaggle-key", "Kaggle Key"),
    ("dacon_token", "dacon", "DACON Personal Token"),
]

# In-memory only for phase 1: a session is lost on restart/redeploy, which
# just means signing in again -- acceptable for proving the login flow
# before anything durable (DynamoDB) is wired up in a later phase.
SESSIONS: dict[str, dict[str, Any]] = {}


def cognito_domain() -> str:
    return os.environ["COGNITO_DOMAIN"]


def cognito_region() -> str:
    return os.environ.get("COGNITO_REGION", "ap-northeast-1")


def cognito_client_id() -> str:
    return os.environ["COGNITO_CLIENT_ID"]


def cognito_client_secret() -> str:
    return os.environ["COGNITO_CLIENT_SECRET"]


def cognito_base_url() -> str:
    return f"https://{cognito_domain()}.auth.{cognito_region()}.amazoncognito.com"


def self_base_url(handler: "GatewayHandler") -> str:
    """This request's own externally-visible origin.

    App Runner terminates TLS in front of the container, so the request
    this process sees is always plain HTTP -- hardcoding https here is
    correct, not a guess, as long as this only ever runs behind that kind
    of TLS-terminating front door.
    """
    host = handler.headers.get("Host", "localhost")
    return f"https://{host}"


def _new_session(claims: dict[str, Any]) -> str:
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = {
        "email": claims.get("email"),
        "sub": claims.get("sub"),
        "expires_at": time.time() + SESSION_TTL_SECONDS,
    }
    return token


def _session_from_cookie(handler: "GatewayHandler") -> dict[str, Any] | None:
    raw = handler.headers.get("Cookie")
    if not raw:
        return None
    jar = http.cookies.SimpleCookie()
    jar.load(raw)
    morsel = jar.get(SESSION_COOKIE)
    if morsel is None:
        return None
    session = SESSIONS.get(morsel.value)
    if session is None or session["expires_at"] < time.time():
        SESSIONS.pop(morsel.value, None)
        return None
    return session


_SECRETS_CLIENT = None


def _secrets_client():
    """Lazy singleton: the App Runner instance role's credentials aren't
    necessarily ready the instant the process starts, and most requests
    never touch secrets at all (only /settings does), so there is no
    reason to build this client at import time.

    Deliberately orchestrator.REGION, not cognito_region(): this gateway
    itself runs wherever App Runner is (ap-northeast-1), but the ECS
    execution role's secretsmanager:GetSecretValue permission is scoped to
    the region the ECS cluster/EFS/task infra actually lives in
    (ap-northeast-2, see deploy/aws/README.ko.md) -- a secret saved via
    cognito_region() would be invisible to that role, found live: /settings
    reported success but the task launch that followed couldn't find it.
    """
    global _SECRETS_CLIENT
    if _SECRETS_CLIENT is None:
        _SECRETS_CLIENT = boto3.client("secretsmanager", region_name=orchestrator.REGION)
    return _SECRETS_CLIENT


def _secret_name(sub: str, suffix: str) -> str:
    return f"research-agent/{sub}/{suffix}"


def _secret_is_set(sub: str, suffix: str) -> bool:
    try:
        _secrets_client().describe_secret(SecretId=_secret_name(sub, suffix))
        return True
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            return False
        raise


def _upsert_secret(sub: str, suffix: str, value: str) -> None:
    """Create the secret on first save, update its value on every save
    after that -- a user changing a key later is the common case, not an
    edge case, so this must never require deleting the old secret first.
    """
    name = _secret_name(sub, suffix)
    client = _secrets_client()
    try:
        client.create_secret(Name=name, SecretString=value)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") != "ResourceExistsException":
            raise
        client.put_secret_value(SecretId=name, SecretString=value)


def _exchange_code_for_claims(code: str, redirect_uri: str) -> dict[str, Any]:
    """Trade an authorization code for the signed-in user's claims.

    Uses /oauth2/userInfo rather than decoding the id_token ourselves: the
    token exchange itself is a direct, TLS-authenticated server-to-server
    call to Cognito (not a token handed to us by an untrusted browser), so
    there is nothing to verify a signature against here that the HTTPS
    connection to Cognito hasn't already guaranteed.
    """
    body = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "client_id": cognito_client_id(),
            "code": code,
            "redirect_uri": redirect_uri,
        }
    ).encode("utf-8")
    basic = base64.b64encode(f"{cognito_client_id()}:{cognito_client_secret()}".encode("utf-8")).decode("ascii")
    token_request = urllib.request.Request(
        f"{cognito_base_url()}/oauth2/token",
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": f"Basic {basic}",
        },
        method="POST",
    )
    with urllib.request.urlopen(token_request, timeout=15) as response:
        tokens = json.loads(response.read().decode("utf-8"))

    userinfo_request = urllib.request.Request(
        f"{cognito_base_url()}/oauth2/userInfo",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    with urllib.request.urlopen(userinfo_request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "ResearchAgentGateway/0.1"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/callback":
            self._handle_callback(parsed)
            return
        if parsed.path == "/logout":
            self._handle_logout()
            return
        if parsed.path == "/healthz":
            self._send_text(HTTPStatus.OK, "ok")
            return
        if parsed.path == "/settings":
            self._handle_settings_get(parsed)
            return
        self._handle_proxy()

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/settings":
            self._handle_settings_post()
            return
        self._handle_proxy()

    def _handle_proxy(self) -> None:
        """Everything that is not one of this gateway's own reserved paths
        (login/logout/health/the key-entry settings page above) belongs to
        research_agent/web_app.py -- proxied through to that user's own
        task, launching one on demand if none is running yet. See
        orchestrator.py's module docstring for why routing to a per-user
        container was chosen over teaching the app itself to be
        multi-tenant.
        """
        session = _session_from_cookie(self)
        if session is None:
            self._redirect(self._authorize_url())
            return
        sub = str(session["sub"])
        email = str(session.get("email") or sub)
        try:
            task = orchestrator.ensure_user_task(sub, email)
        except orchestrator.TaskLaunchError as error:
            self._send_html(HTTPStatus.BAD_GATEWAY, _render_error("task_launch_failed", str(error)))
            return
        self._proxy_to(task["endpoint"])

    def _proxy_to(self, endpoint: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length", "connection"}
        }
        headers["X-Gateway-Auth"] = orchestrator.GATEWAY_SHARED_SECRET
        request = urllib.request.Request(f"{endpoint}{self.path}", data=body, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                self._relay_response(response.status, response.getheaders(), response.read())
        except urllib.error.HTTPError as error:
            self._relay_response(error.code, error.headers.items(), error.read())
        except (urllib.error.URLError, TimeoutError) as error:
            self._send_html(HTTPStatus.BAD_GATEWAY, _render_error("backend_unreachable", str(error)))

    def _relay_response(self, status: int, headers: Any, body: bytes) -> None:
        self.send_response(status)
        for key, value in headers:
            if key.lower() in {"transfer-encoding", "connection"}:
                continue
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _handle_settings_get(self, parsed: urllib.parse.ParseResult) -> None:
        session = _session_from_cookie(self)
        if session is None:
            self._redirect(self._authorize_url())
            return
        sub = str(session["sub"])
        status = {suffix: _secret_is_set(sub, suffix) for _, suffix, _ in SECRET_FIELDS}
        saved = (urllib.parse.parse_qs(parsed.query).get("saved") or [""])[0] == "1"
        self._send_html(HTTPStatus.OK, _render_settings(status, saved=saved))

    def _handle_settings_post(self) -> None:
        session = _session_from_cookie(self)
        if session is None:
            self._redirect(self._authorize_url())
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw_body = self.rfile.read(length) if length else b""
        form = urllib.parse.parse_qs(raw_body.decode("utf-8"))
        sub = str(session["sub"])
        for field_name, suffix, _ in SECRET_FIELDS:
            value = (form.get(field_name) or [""])[0].strip()
            # Blank means "leave this one alone" -- the form never shows a
            # saved value back, so an empty field is "unchanged", not "clear
            # this key". Clearing is a distinct, explicit action this phase
            # does not implement yet.
            if value:
                _upsert_secret(sub, suffix, value)
        self._redirect("/settings?saved=1")

    def _handle_callback(self, parsed: urllib.parse.ParseResult) -> None:
        query = urllib.parse.parse_qs(parsed.query)
        error = (query.get("error") or [""])[0]
        if error:
            self._send_html(
                HTTPStatus.BAD_REQUEST,
                _render_error(error, (query.get("error_description") or [""])[0]),
            )
            return
        code = (query.get("code") or [""])[0]
        if not code:
            self._send_html(HTTPStatus.BAD_REQUEST, _render_error("missing_code", ""))
            return
        try:
            claims = _exchange_code_for_claims(code, f"{self_base_url(self)}/callback")
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError) as error:
            self._send_html(HTTPStatus.BAD_GATEWAY, _render_error("token_exchange_failed", str(error)))
            return
        token = _new_session(claims)
        cookie = http.cookies.SimpleCookie()
        cookie[SESSION_COOKIE] = token
        cookie[SESSION_COOKIE]["path"] = "/"
        cookie[SESSION_COOKIE]["httponly"] = True
        cookie[SESSION_COOKIE]["secure"] = True
        cookie[SESSION_COOKIE]["samesite"] = "Lax"
        cookie[SESSION_COOKIE]["max-age"] = SESSION_TTL_SECONDS
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", cookie[SESSION_COOKIE].OutputString())
        self.end_headers()

    def _handle_logout(self) -> None:
        cookie = http.cookies.SimpleCookie()
        cookie[SESSION_COOKIE] = ""
        cookie[SESSION_COOKIE]["path"] = "/"
        cookie[SESSION_COOKIE]["max-age"] = 0
        raw = self.headers.get("Cookie")
        if raw:
            jar = http.cookies.SimpleCookie()
            jar.load(raw)
            morsel = jar.get(SESSION_COOKIE)
            if morsel is not None:
                SESSIONS.pop(morsel.value, None)
        logout_url = (
            f"{cognito_base_url()}/logout?"
            + urllib.parse.urlencode({"client_id": cognito_client_id(), "logout_uri": f"{self_base_url(self)}/"})
        )
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", logout_url)
        self.send_header("Set-Cookie", cookie[SESSION_COOKIE].OutputString())
        self.end_headers()

    def _authorize_url(self) -> str:
        params = {
            "client_id": cognito_client_id(),
            "response_type": "code",
            "scope": "openid email profile",
            "redirect_uri": f"{self_base_url(self)}/callback",
        }
        return f"{cognito_base_url()}/login?" + urllib.parse.urlencode(params)

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.end_headers()

    def _send_html(self, status: HTTPStatus, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_text(self, status: HTTPStatus, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        print(f"{self.address_string()} - - [{self.log_date_time_string()}] {format % args}", flush=True)


def _render_settings(status: dict[str, bool], *, saved: bool) -> str:
    notice = "<p>저장했습니다.</p>" if saved else ""
    rows = []
    for field_name, suffix, label in SECRET_FIELDS:
        state = "설정됨 (변경하려면 새 값을 입력하세요)" if status.get(suffix) else "미설정"
        input_type = "password" if suffix != "kaggle-username" else "text"
        rows.append(
            f"""<p>
  <label>{html_escape(label)} <small>({state})</small><br>
  <input type="{input_type}" name="{field_name}" autocomplete="off">
  </label>
</p>"""
        )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>API 키 설정</title></head>
<body>
<h1>API 키 설정</h1>
<p>여기서 입력한 키는 회원님의 실험 실행에만 쓰이며, 다른 사용자와 공유되지 않습니다.</p>
{notice}
<form method="post" action="/settings">
{"".join(rows)}
<button type="submit">저장</button>
</form>
<p><a href="/">돌아가기</a></p>
</body></html>
"""


def _render_error(code: str, detail: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Login failed</title></head>
<body>
<h1>로그인 실패</h1>
<p>{html_escape(code)}</p>
<p>{html_escape(detail)}</p>
<p><a href="/">다시 시도</a></p>
</body></html>
"""


def html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main() -> int:
    orchestrator.start_idle_reaper()
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), GatewayHandler)
    print(f"Research Agent gateway listening on port {port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
