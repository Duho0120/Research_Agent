"""PyInstaller entry point for the standalone Windows build.

Not used by the Docker image or `python -m research_agent.web_app` (dev)
paths -- those keep working exactly as before. This just adds the pieces
that only make sense for a double-clicked .exe: a fixed per-user data
directory, first-run template seeding, loading saved API keys before the
app reads them from os.environ, and opening the browser automatically
since there is no one around to type localhost:8080 themselves.
"""

from __future__ import annotations

import os
import threading
import webbrowser
from http.server import ThreadingHTTPServer

from research_agent.bootstrap import ensure_local_data_dir
from research_agent.local_credentials import apply_credentials_to_environ
from research_agent.web_app import ResearchAgentHandler


def main() -> int:
    apply_credentials_to_environ()
    ensure_local_data_dir()
    # scripts/generic_workspace_auto_loop.py's runtime watchdog defaults to
    # a 2-hour cap to bound cloud compute cost -- irrelevant on a student's
    # own machine, and a slower local CPU could legitimately need longer
    # than that for one trial. subprocess.Popen (local_app.py) inherits this
    # process's environment, so setting it once here reaches the loop
    # without touching that script's own AWS-facing default.
    os.environ.setdefault("RESEARCH_AGENT_MAX_RUNTIME_SECONDS", "0")

    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("127.0.0.1", port), ResearchAgentHandler)
    url = f"http://127.0.0.1:{port}"
    print("Research Agent")
    print(f"URL: {url}")
    print("이 창을 닫으면 Research Agent가 종료됩니다.")

    threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
