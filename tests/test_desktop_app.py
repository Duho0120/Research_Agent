import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from contextlib import closing
from unittest.mock import Mock, patch
from urllib.parse import urlencode

from research_agent import desktop_app


class DesktopAppTest(unittest.TestCase):
    def test_personal_delete_opens_typed_confirmation_and_preserves_server_phrase(self):
        from bs4 import BeautifulSoup
        from research_agent.web_app import delete_experiment_modal
        markup = '<html><head></head><body>' + delete_experiment_modal({"competition": "demo", "topic": "내 실험"}) + '</body></html>'
        soup = BeautifulSoup(desktop_app.personal_page(markup), 'html.parser')
        self.assertEqual('true', soup.select_one('#delete-modal')['data-direct-confirm'])
        self.assertTrue(soup.select_one('#delete-step-confirm').has_attr('hidden'))
        self.assertFalse(soup.select_one('#delete-step-type').has_attr('hidden'))
        self.assertEqual('내 실험 지우기', soup.select_one('#delete-confirm-submit')['data-expected'])
        self.assertTrue(soup.select_one('#delete-confirm-submit').has_attr('disabled'))
        self.assertTrue(soup.select_one('#delete-confirm-input').has_attr('required'))
        original = BeautifulSoup(markup, 'html.parser')
        self.assertTrue(original.select_one('#delete-step-type').has_attr('hidden'))

    def test_personal_saved_credentials_override_stale_inherited_credentials(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            'KAGGLE_API_TOKEN': 'KGAT_stale', 'KAGGLE_KEY': 'stale',
        }), patch('research_agent.bootstrap.ensure_local_data_dir'), \
             patch('research_agent.local_credentials.load_credentials', return_value={'kaggle_key': 'KGAT_saved'}):
            desktop_app.configure_desktop_environment(Path(directory))
            self.assertEqual('KGAT_saved', os.environ['KAGGLE_API_TOKEN'])
            self.assertNotIn('KAGGLE_KEY', os.environ)

    def test_environment_uses_personal_data_and_disables_cloud_and_auth(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "RESEARCH_AGENT_DEPLOYMENT_MODE": "aws", "RESEARCH_AGENT_AUTH_ENABLED": "1",
            "RESEARCH_AGENT_ECS_EXECUTION_ENABLED": "1", "RESEARCH_AGENT_GATEWAY_SHARED_SECRET": "private",
        }), patch("research_agent.bootstrap.ensure_local_data_dir"), patch("research_agent.local_credentials.apply_credentials_to_environ"):
            root = desktop_app.configure_desktop_environment(Path(directory))
            self.assertEqual(root, Path(directory).resolve())
            self.assertEqual("local", os.environ["RESEARCH_AGENT_DEPLOYMENT_MODE"])
            self.assertEqual("0", os.environ["RESEARCH_AGENT_AUTH_ENABLED"])
            self.assertEqual("0", os.environ["RESEARCH_AGENT_ECS_EXECUTION_ENABLED"])
            self.assertNotIn("RESEARCH_AGENT_GATEWAY_SHARED_SECRET", os.environ)
            self.assertTrue(os.environ["RESEARCH_AGENT_RUNTIME_DIR"].startswith(str(root)))

    def test_personal_view_does_not_change_original_html(self):
        html = '<html><head><title>Shared</title></head><body><aside class="catalog-v2-sidebar"><nav><a href="/announcements">Notice</a></nav></aside><a href="/admin/access">Admin</a><button id="qa-fab">Q</button><header class="dashboard-v2-title"><h1>Shared</h1></header><button id="experiment-control-button">Run</button></body></html>'
        result = desktop_app.personal_page(html)
        self.assertNotIn('href="/announcements"', result)
        self.assertNotIn('href="/admin/', result)
        self.assertNotIn('id="qa-fab"', result)
        self.assertIn('id="experiment-control-button"', result)
        self.assertIn('/announcements', html)

    def test_close_continue_cancel_and_graceful_stop(self):
        stop = Mock()
        state = {"status": "running", "competition": "personal"}
        self.assertFalse(desktop_app.close_decision(state, lambda: "cancel", stop))
        self.assertTrue(desktop_app.close_decision(state, lambda: "continue", stop))
        stop.assert_not_called()
        self.assertTrue(desktop_app.close_decision(state, lambda: "stop", stop))
        stop.assert_called_once_with("personal")
        choose = Mock()
        self.assertTrue(desktop_app.close_decision({"status": "completed"}, choose, stop))
        choose.assert_not_called()

    def test_worker_dispatch_does_not_open_gui(self):
        with patch("research_agent.desktop_app.runpy.run_module") as run, patch.object(desktop_app.sys, "argv", []):
            self.assertTrue(desktop_app.run_worker_arguments(["-B", "-m", "research_agent.cli", "--help"]))
            run.assert_called_once_with("research_agent.cli", run_name="__main__", alter_sys=True)
        self.assertFalse(desktop_app.run_worker_arguments(["--data-dir", "personal"]))

    def test_worker_dispatch_accepts_isolated_resource_tracker_flags(self):
        with patch.object(desktop_app.sys, "argv", []):
            self.assertTrue(desktop_app.run_worker_arguments(["-B", "-S", "-I", "-c", "pass"]))

    def test_frozen_windows_worker_uses_thread_backend_without_changing_source_runs(self):
        from joblib import parallel_config
        with patch.object(desktop_app.sys, "frozen", True, create=True), \
             patch.object(desktop_app.sys, "argv", []), \
             patch("joblib.parallel_config", wraps=parallel_config) as backend, \
             patch("research_agent.desktop_app.runpy.run_module"):
            self.assertTrue(desktop_app.run_worker_arguments(["-m", "research_agent.cli"]))
            backend.assert_called_once_with(backend="threading")
        with patch.object(desktop_app.sys, "frozen", False, create=True), \
             patch.object(desktop_app.sys, "argv", []), \
             patch("joblib.parallel_config") as backend:
            self.assertTrue(desktop_app.run_worker_arguments(["-c", "pass"]))
            backend.assert_not_called()

    def test_frozen_loky_worker_uses_positional_handle_before_stdlib_dispatch(self):
        worker = Mock()
        with patch.object(desktop_app.sys, "frozen", True, create=True), \
             patch.object(desktop_app.sys, "argv", ["personal.exe", "--multiprocessing-fork", "456"]), \
             patch.object(desktop_app.os, "getppid", return_value=123), \
             patch.dict(desktop_app.sys.modules, {"joblib.externals.loky.backend.popen_loky_win32": worker}):
            self.assertTrue(desktop_app.dispatch_frozen_parallel_worker())
            worker.main.assert_called_once_with(pipe_handle=456, parent_pid=123)
        with patch.object(desktop_app.sys, "frozen", True, create=True), \
             patch.object(desktop_app.sys, "argv", ["personal.exe", "--multiprocessing-fork", "parent_pid=1"]):
            self.assertFalse(desktop_app.dispatch_frozen_parallel_worker())

    def test_desktop_design_keeps_existing_experiment_links_and_escapes_names(self):
        html = '<html><head></head><body><aside class="catalog-v2-sidebar"></aside><input id="current-competition" value="bike-sharing-demand"><select id="dashboard-experiment"><option value="bike-sharing-demand">Bike</option><option value="a&amp;b">A &amp; B</option></select><header class="dashboard-v2-title"><h1>Old</h1></header></body></html>'
        result = desktop_app.personal_page(html)
        self.assertIn('personal-workspace-style', result)
        self.assertIn('competition=bike-sharing-demand', result)
        self.assertIn('competition=a%26b', result)
        self.assertIn('/_desktop/assets/lucide.min.js', result)
        self.assertIn('personal-experiment active', result)
        self.assertIn('<h1>Bike</h1>', result)

    def test_personal_experiment_names_use_topics_and_fall_back_to_ids(self):
        from bs4 import BeautifulSoup
        html = '<html><head></head><body><aside class="catalog-v2-sidebar"></aside><input id="current-competition" value="236716"><select id="dashboard-experiment"><option value="236716">236716 | 모기 비행 궤적 예측 | ready</option><option value="missing">missing | - | ready</option><option value="special">special | A &amp; &lt;B&gt; | ready</option></select><header class="dashboard-v2-title"><h1>Old</h1></header></body></html>'
        soup = BeautifulSoup(desktop_app.personal_page(html), "html.parser")
        links = soup.select(".personal-experiment")
        self.assertEqual(["모기 비행 궤적 예측", "이름 없는 실험", "A & <B>"],
                         [link.get_text(strip=True) for link in links])
        self.assertEqual("모기 비행 궤적 예측", soup.select_one("h1").get_text())
        self.assertEqual("/?competition=236716", links[0]["href"])
        self.assertNotIn("236716", links[0]["title"])
        self.assertEqual([], links[2].select("b"))
        self.assertIn("236716 | 모기 비행 궤적 예측 | ready", html)

    def test_execution_actions_return_json_and_status_updates_only_changed_trial_rows(self):
        from research_agent import web_app

        snapshot = {
            "competition": "fixture", "state": "running", "current_trial": "trial_001",
            "next_trial": "trial_002", "loop": {"status": "running"},
        }
        with patch.dict(os.environ, {"RESEARCH_AGENT_AUTH_ENABLED": "0", "RESEARCH_AGENT_DEPLOYMENT_MODE": "local"}), \
             patch.object(web_app, "app_state", return_value={"ok": True, "snapshot": snapshot}) as app_state, \
             patch.object(web_app, "start_from_form", return_value="자동 실험을 시작했습니다.") as start, \
             patch.object(web_app, "trial_table", return_value='<button data-open-trial-detail="trial_001">보기</button>') as table:
            server = desktop_app.create_server()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with closing(http.client.HTTPConnection("127.0.0.1", server.server_port)) as client:
                    headers = {"Cookie": f"{server.cookie_name}={server.access_token}"}
                    form = urlencode({"action": "start", "competition": "fixture", "trial_count": "1"})
                    client.request("POST", "/action", form, {**headers, "Accept": "application/json"})
                    response = client.getresponse()
                    self.assertEqual(200, response.status)
                    self.assertEqual("자동 실험을 시작했습니다.", json.loads(response.read())["message"])
                    start.assert_called_once()

                    status_url = "/api/status?competition=fixture&execution=1"
                    client.request("GET", status_url, headers=headers)
                    update = json.loads(client.getresponse().read())
                    self.assertTrue(update["active"])
                    self.assertIn("회차 상세 보기", update["trials"])

                    client.request("GET", status_url + "&trial_version=" + update["trial_version"], headers=headers)
                    self.assertNotIn("trials", json.loads(client.getresponse().read()))
                    app_state.assert_called_with(competition="fixture", fresh=True)
                    table.assert_called_once()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_server_binds_loopback_and_blocks_untrusted_requests(self):
        with patch.dict(os.environ, {"RESEARCH_AGENT_AUTH_ENABLED": "0"}), patch("research_agent.web_app.ResearchAgentHandler._gateway_auth_ok", return_value=True):
            server = desktop_app.create_server()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.assertEqual("127.0.0.1", server.server_address[0])
                def request(path, *, cookie=None, origin=None, method="GET"):
                    client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    headers = {}
                    if cookie: headers["Cookie"] = cookie
                    if origin: headers["Origin"] = origin
                    client.request(method, path, headers=headers)
                    response = client.getresponse()
                    result = response.status, dict(response.getheaders()), response.read()
                    client.close()
                    return result
                self.assertEqual(403, request("/health")[0])
                status, headers, _ = request("/_desktop/open?token=" + server.access_token)
                self.assertEqual(303, status)
                cookie = headers["Set-Cookie"].split(";")[0]
                self.assertIn("HttpOnly", headers["Set-Cookie"])
                self.assertEqual(200, request("/health", cookie=cookie)[0])
                self.assertEqual(403, request("/health", cookie=cookie, origin="https://outside.example")[0])
                self.assertEqual(404, request("/announcements", cookie=cookie)[0])
                self.assertEqual(404, request("/api/announcements/save", cookie=cookie, method="POST")[0])
                self.assertEqual(403, request("/_desktop/assets/lucide.min.js")[0])
                self.assertEqual(200, request("/_desktop/assets/lucide.min.js", cookie=cookie)[0])
                self.assertEqual(404, request("/_desktop/assets/../desktop_app.py", cookie=cookie)[0])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_knowledge_graph_is_private_and_competition_scoped(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "RESEARCH_AGENT_AUTH_ENABLED": "0", "RESEARCH_AGENT_PAPER_REVIEW_ROOT": directory,
        }), patch("research_agent.web_app.ResearchAgentHandler._gateway_auth_ok", return_value=True):
            root = Path(directory)
            for competition in ("bike-sharing-demand", "other"):
                folder = root / competition
                folder.mkdir()
                node = {"id": competition, "type": "candidate",
                        "reading": {"title": competition, "intro": f"<{competition}>"}}
                (folder / "knowledge_graph.json").write_text(json.dumps({
                    "competition": competition, "graph": {"nodes": [node], "edges": []},
                }), encoding="utf-8")
            with desktop_app.create_server() as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    def get(path, cookie=""):
                        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        try:
                            client.request("GET", path, headers={"Cookie": cookie})
                            response = client.getresponse()
                            return response.status, response.getheader("Set-Cookie"), response.read().decode()
                        finally:
                            client.close()

                    path = "/_desktop/knowledge-graph?competition=bike-sharing-demand"
                    self.assertEqual(403, get(path)[0])
                    self.assertEqual(403, get("/_desktop/knowledge-graph")[0])
                    _, session, _ = get("/_desktop/open?token=" + server.access_token)
                    cookie = session.split(";")[0]
                    status, _, body = get(path, cookie)
                    self.assertEqual(200, status)
                    self.assertIn("&lt;bike-sharing-demand&gt;", body)
                    self.assertNotIn("&lt;other&gt;", body)
                    self.assertEqual(400, get(path + "&node=other", cookie)[0])
                    self.assertIn("&lt;other&gt;", get("/_desktop/knowledge-graph?competition=other", cookie)[2])
                    status, _, overall = get("/_desktop/knowledge-graph", cookie)
                    self.assertEqual(200, status)
                    self.assertIn("전체 지식", overall)
                    self.assertIn("등록된 공용 논문 지식이 아직 없습니다", overall)
                    self.assertNotIn("&lt;bike-sharing-demand&gt;", overall)
                    self.assertNotIn("&lt;other&gt;", overall)
                    self.assertIn("이 실험의 지식이 쌓이면", get("/_desktop/knowledge-graph?competition=missing", cookie)[2])
                    self.assertIn("/_desktop/knowledge-graph", get("/paper-review?competition=other", cookie)[2])
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

    def test_pipeline_nodes_follow_latest_completed_round_without_paper_knowledge(self):
        from research_agent import paths
        from research_agent.desktop_knowledge import knowledge_graph, render_graph

        with tempfile.TemporaryDirectory() as directory, patch.object(paths, "ROOT", Path(directory)):
            root = Path(directory)
            competition = "sample-classification"

            def write_round(number, status, target):
                trial = f"trial_{number:03}"
                folder = root / "experiments" / competition / trial
                identity = {"competition": competition, "trial_id": trial}
                for name, payload in {
                    "metrics.json": {**identity, "metric": "accuracy", "cv_score": .81234},
                    "internal/workspace_run.json": {"status": status},
                    "internal/pipeline_structure.json": {**identity, "stages": [
                        {"id": "data_load", "included": True, "structured_details": {"target_column": target}},
                    ]},
                }.items():
                    path = folder / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(payload), encoding="utf-8")

            write_round(1, "completed", "class_name")
            write_round(2, "failed", "incomplete_target")
            graph = knowledge_graph(competition, [competition], root=root / "paper_review")
            self.assertEqual([], graph["nodes"])
            page = render_graph(competition, graph, "data")
            self.assertIn("<dt>예측 대상</dt><dd>class_name</dd>", page)
            self.assertIn("trial_detail=trial_001", page)
            self.assertNotIn("incomplete_target", page)

            write_round(2, "completed", "updated_target")
            page = render_graph(competition, graph, "data")
            self.assertIn("<dt>예측 대상</dt><dd>updated_target</dd>", page)
            self.assertIn("trial_detail=trial_002", page)
