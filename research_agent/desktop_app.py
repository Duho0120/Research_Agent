"""Private Windows shell; the deployed web entry point is unchanged."""
from __future__ import annotations

import argparse
import ctypes
from contextlib import nullcontext
import hmac
import http.cookies
import json
import os
from pathlib import Path
import runpy
import secrets
import sys
import threading
from urllib.parse import parse_qs, urlparse


def dispatch_frozen_parallel_worker() -> bool:
    # loky uses a positional pipe handle; stdlib freeze_support expects key=value.
    if getattr(sys, "frozen", False) and len(sys.argv) == 3 and sys.argv[1] == "--multiprocessing-fork" and sys.argv[2].isdigit():
        from joblib.externals.loky.backend.popen_loky_win32 import main
        main(pipe_handle=int(sys.argv[2]), parent_pid=os.getppid())
        return True
    return False


def configure_desktop_environment(data_dir: Path | None = None) -> Path:
    root = (data_dir or Path.home() / "ResearchAgent").expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "RESEARCH_AGENT_DATA_ROOT": str(root),
        "RESEARCH_AGENT_RUNTIME_DIR": str(root / "demo_workspaces" / "_runtime"),
        "RESEARCH_AGENT_DEPLOYMENT_MODE": "local",
        "RESEARCH_AGENT_AUTH_ENABLED": "0",
        "RESEARCH_AGENT_ECS_EXECUTION_ENABLED": "0",
        "RESEARCH_AGENT_MAX_RUNTIME_SECONDS": "0",
        "RESEARCH_AGENT_LOAD_DEMO_SEED": "0",
    })
    for name in ("RESEARCH_AGENT_STORAGE_DIR", "RESEARCH_AGENT_GATEWAY_SHARED_SECRET", "RESEARCH_AGENT_AUTH_DB"):
        os.environ.pop(name, None)
    from .bootstrap import ensure_local_data_dir
    from .local_credentials import apply_credentials_to_environ, load_credentials, set_credentials_environ
    ensure_local_data_dir()
    apply_credentials_to_environ()
    # Personal settings are explicit user choices and must survive app restarts.
    set_credentials_environ(load_credentials(), overwrite=True)
    return root


def run_worker_arguments(arguments: list[str]) -> bool:
    """Frozen sys.executable also serves the experiment's Python subprocesses."""
    args = list(arguments)
    while args and args[0] in {"-B", "-u", "-S", "-s", "-I", "-E", "-O", "-OO"}:
        args.pop(0)
    if not args:
        return False
    script = args[0].endswith(".py") and Path(args[0]).is_file()
    if not script and not (args[0] in {"-m", "-c"} and len(args) > 1):
        return False
    context = nullcontext()
    if getattr(sys, "frozen", False) and os.name == "nt":
        from joblib import parallel_config
        context = parallel_config(backend="threading")
    with context:
        if args[0] == "-m":
            sys.argv = args[1:]
            runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        elif args[0] == "-c":
            sys.argv = ["-c", *args[2:]]
            exec(compile(args[1], "<worker>", "exec"), {"__name__": "__main__"})
        else:
            sys.argv = args
            runpy.run_path(args[0], run_name="__main__")
    return True


def personal_page(body: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(body, "html.parser")
    for node in soup.select('a[href="/experiments"], a[href^="/admin/"], a[href^="/announcements"], a[href^="/login"], a[href^="/signup"], #qa-fab, #qa-widget'):
        if "catalog-v2-brand" in node.get("class", []) or "catalog-v2-logo-mark" in node.get("class", []):
            node["href"] = "/"
        else:
            node.decompose()
    if soup.title:
        soup.title.string = "Research Agent · 개인 실험"
    heading = soup.select_one(".dashboard-v2-title h1")
    if heading:
        heading.string = "내 실험"
    navigation = soup.select_one(".catalog-v2-sidebar nav")
    if navigation:
        navigation.clear()
        for href, title, symbol in (("/", "내 실험", "⌂"), ("/settings", "API 설정", "⚙")):
            link = soup.new_tag("a", href=href, title=title)
            icon = soup.new_tag("span", attrs={"aria-hidden": "true"})
            icon.string = symbol
            label = soup.new_tag("b")
            label.string = title
            link.extend([icon, label])
            navigation.append(link)
    from .desktop_view import decorate_personal_page
    decorate_personal_page(soup)
    from .bike_pipeline_preview import decorate_bike_preview
    decorate_bike_preview(soup)
    return str(soup)


def create_server():
    from http.server import ThreadingHTTPServer
    from .web_app import ResearchAgentHandler

    class PersonalHandler(ResearchAgentHandler):
        def _allowed(self) -> bool:
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != origin.removeprefix("http://"):
                self.send_error(403)
                return False
            if self.headers.get("Origin") not in (None, origin):
                self.send_error(403)
                return False
            cookies = http.cookies.SimpleCookie()
            try:
                cookies.load(self.headers.get("Cookie", ""))
            except http.cookies.CookieError:
                self.send_error(403)
                return False
            value = cookies.get(self.server.cookie_name)
            if not value or not hmac.compare_digest(value.value, self.server.access_token):
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/_desktop/open":
                token = (parse_qs(parsed.query).get("token") or [""])[0]
                if not hmac.compare_digest(token, self.server.access_token):
                    self.send_error(403)
                    return
                self.send_response(303)
                self.send_header("Set-Cookie", f"{self.server.cookie_name}={token}; Path=/; HttpOnly; SameSite=Strict")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                return
            if not self._allowed():
                return
            if parsed.path == "/_desktop/pipeline-preview":
                from .bike_pipeline_preview import COMPETITION, render_preview, render_reference
                query = parse_qs(parsed.query)
                competition = (query.get("competition") or [COMPETITION])[0]
                trial_id = (query.get("trial") or [""])[0]
                try:
                    renderer = render_preview if (query.get("view") or [""])[0] == "records" else render_reference
                    body = renderer(competition, trial_id)
                except FileNotFoundError:
                    self.send_error(404, "Pipeline record not found")
                except (ValueError, OSError):
                    self.send_error(400, "Invalid pipeline request")
                else:
                    ResearchAgentHandler._send_html(self, body)
                return
            if parsed.path.startswith("/_desktop/assets/"):
                assets = {"lucide.min.js": "application/javascript", "app.png": "image/png", "app.ico": "image/x-icon"}
                name = parsed.path.removeprefix("/_desktop/assets/")
                if name not in assets:
                    self.send_error(404)
                    return
                data = (Path(__file__).parent / "assets" / "desktop" / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", assets[name])
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return
            if parsed.path == "/experiments":
                self._redirect("/")
                return
            if parsed.path == "/api/qa/unread":
                self._send_json({"ok": True, "unread_count": 0})
                return
            if self._private_route(parsed.path):
                self.send_error(404)
                return
            super().do_GET()

        @staticmethod
        def _private_route(path):
            return path in {"/login", "/signup", "/logout"} or path.startswith(("/admin/", "/announcements", "/api/announcements", "/api/qa/", "/api/tutorial/"))

        def do_POST(self):
            if not self._allowed():
                return
            if self._private_route(urlparse(self.path).path):
                self.send_error(404)
                return
            super().do_POST()

        def _send_html(self, body, **kwargs):
            super()._send_html(personal_page(body), **kwargs)

        def log_message(self, format, *args):
            # Do not put the local capability URL in logs.
            if urlparse(self.path).path != "/_desktop/open":
                super().log_message(format, *args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), PersonalHandler)
    server.access_token = secrets.token_urlsafe(32)
    server.cookie_name = f"ra_desktop_{server.server_port}"
    return server


def close_decision(state: dict, choose, request_stop) -> bool:
    if state.get("status") not in {"running", "starting", "resuming"}:
        return True
    answer = choose()
    if answer not in {"stop", "continue"}:
        return False
    if answer == "stop":
        request_stop(str(state.get("competition") or ""))
    return True


def main(arguments: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if arguments is None else arguments)
    if getattr(sys, "frozen", False) and run_worker_arguments(args):
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--verify-window", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--inspect-port", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args(args)
    root = configure_desktop_environment(options.data_dir)
    import webview
    from . import cli_app
    server = create_server()
    thread = threading.Thread(target=server.serve_forever, name="personal-app", daemon=True)
    thread.start()
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["ALLOW_FILE_URLS"] = False
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    if options.inspect_port:
        webview.settings["REMOTE_DEBUGGING_PORT"] = options.inspect_port
    url = f"http://127.0.0.1:{server.server_port}/_desktop/open?token={server.access_token}"
    window = webview.create_window("Research Agent · 개인 실험", url, width=1440, height=960, min_size=(1000, 680), text_select=True)

    def closing():
        state = cli_app._reconcile_dead_loop_process(cli_app.load_json(cli_app.loop_state_path()))
        def choose():
            answer = ctypes.windll.user32.MessageBoxW(0,
                "실험이 실행 중입니다.\n\n예: 현재 회차를 마친 뒤 중단하고 앱 닫기\n아니오: 실험을 계속 실행하고 앱만 닫기\n취소: 앱으로 돌아가기",
                "실험 실행 중", 3 | 0x20 | 0x200)
            return {6: "stop", 7: "continue", 2: "cancel"}.get(answer, "cancel")
        return close_decision(state, choose, cli_app.request_experiment_stop)

    window.events.closing += closing
    if options.verify_window:
        def verify():
            result = window.evaluate_js("({title:document.title,heading:document.querySelector('h1')?.innerText,forbidden:document.querySelectorAll('a[href^=\"/announcements\"],a[href^=\"/admin/\"],#qa-fab').length,overflow:Math.max(0,document.documentElement.scrollWidth-innerWidth),url:location.pathname})")
            options.verify_window.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            window.destroy()
        window.events.loaded += verify
    try:
        webview.start(gui="edgechromium", private_mode=True, storage_path=str(root / "window_cache"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
