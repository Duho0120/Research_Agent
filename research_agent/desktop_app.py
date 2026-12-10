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
import sqlite3
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlencode, urlparse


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
        "RESEARCH_AGENT_DESKTOP_PAPER": "1",
    })
    if not os.environ.get("RESEARCH_AGENT_PAPER_REVIEW_ROOT", "").strip():
        os.environ["RESEARCH_AGENT_PAPER_REVIEW_ROOT"] = str(root / "paper_review")
    os.environ.setdefault("RESEARCH_AGENT_GRAPH_LLM", "1")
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
    for node in soup.select('a[href^="/admin/"], a[href^="/announcements"], a[href^="/login"], a[href^="/signup"], #qa-fab, #qa-widget'):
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
    return str(soup)


def create_server():
    from http.server import ThreadingHTTPServer
    from .web_app import ResearchAgentHandler
    paper_lock = threading.Lock()
    registration_lock = threading.Lock()

    class PersonalHandler(ResearchAgentHandler):
        desktop_knowledge = True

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
                self.send_header("Location", "/experiments")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                return
            if not self._allowed():
                return
            if parsed.path == '/api/artifact':
                from .web_app import load_artifact_content
                from .trial_artifact_view import artifact_view
                relative = (parse_qs(parsed.query).get('path') or [''])[0]
                try:
                    payload = load_artifact_content(relative)
                    try:
                        view = artifact_view(payload)
                    except (OSError, ValueError, TypeError, KeyError, AttributeError):
                        view = None
                    if view is not None:
                        payload['change_view'] = view
                    self._send_json({'ok': True, **payload})
                except FileNotFoundError:
                    self._send_json({'ok': False, 'message': '산출물을 찾을 수 없습니다.'}, status=404)
                except ValueError:
                    self._send_json({'ok': False, 'message': '잘못된 산출물 경로입니다.'}, status=400)
                return
            if parsed.path == '/_desktop/execution-progress':
                from .local_progress import payload
                query=parse_qs(parsed.query)
                try:
                    self._send_json(payload(query.get('competition',[''])[0],query.get('trial',[''])[0],query.get('attempt',[''])[0]))
                except (ValueError,OSError,KeyError,TypeError) as error:
                    self._send_json({'ok':False,'message':str(error)},status=400)
                return
            if parsed.path == "/_desktop/knowledge-graph":
                import sqlite3
                from .desktop_knowledge import graph_message, graph_scopes, knowledge_graph, render_graph
                from .web_app import _registered_competition_ids

                query = parse_qs(parsed.query)
                competition = query.get("competition", [""])[0]
                scopes = graph_scopes(_registered_competition_ids())
                try:
                    graph = knowledge_graph(competition, scopes)
                    if graph is None:
                        raise FileNotFoundError
                    page = render_graph(competition, graph, query.get("node", [""])[0],
                                        query.get("tab", ["summary"])[0], scopes=scopes)
                except FileNotFoundError:
                    page = graph_message(competition, "이 실험의 지식이 쌓이면 여기에 표시됩니다.", scopes)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
                    self._send_html(graph_message(competition, "지식 그래프 기록이나 선택한 노드를 확인하세요.", scopes), status=400)
                    return
                self._send_html(page)
                return
            if parsed.path == '/_desktop/paper-panel':
                from .paper_modal import panel
                query = parse_qs(parsed.query)
                try:
                    payload = panel(query.get('competition',[''])[0],query.get('proposal',[''])[0],query.get('request',[''])[0],
                                    include_composer=query.get('composer')!=['0'])
                    from .paper_run_status import activity
                    current=activity(query.get('competition',[''])[0],query.get('proposal',[''])[0])
                    self._send_json({**payload,'busy':current['active'],'activity':current})
                except (ValueError,OSError,KeyError,TypeError) as error:
                    self._send_json({'message':str(error)},status=400)
                return
            if parsed.path == '/_desktop/personal-plan-status':
                from .personal_plan_update import public_status
                try:
                    self._send_json(public_status(parse_qs(parsed.query).get('competition', [''])[0]))
                except (ValueError, OSError) as error:
                    self._send_json({'message':str(error)}, status=400)
                return
            if parsed.path.startswith("/_desktop/assets/"):
                assets = {"lucide.min.js": "application/javascript", "registration.js": "application/javascript", "settings.js":"application/javascript", 'busy.js':'application/javascript', 'paper-modal.js':'application/javascript', 'progress.js':'application/javascript',
                          "app.png": "image/png", "app.ico": "image/x-icon"}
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
            if parsed.path in {"/", "/experiments"}:
                from .desktop_view import render_personal_catalog
                from .personal_experiment import load_registration
                from .paths import competition_dir
                from .web_app import _load_experiments_safely

                query = parse_qs(parsed.query)
                requested = query.get("competition", [""])[0].strip()
                if parsed.path == "/" and load_registration(requested) and (
                    query.get('details') == ['1'] or not (competition_dir(requested) / 'execution_profile.yaml').is_file()
                ):
                    self._personal_experiment_page(requested)
                    return
                experiments = _load_experiments_safely()
                if parsed.path == "/experiments" or not any(row["competition"] == requested for row in experiments):
                    from .personal_experiment import draft_values, load_datasets

                    resume_id = query.get("resume", [""])[0]
                    resume = load_registration(resume_id)
                    draft = ({"experiment_id": resume_id, "values": draft_values(resume_id, resume), "datasets": load_datasets(resume_id)}
                             if resume and resume["status"] == "draft" else None)
                    self._send_html(render_personal_catalog(experiments, query.get("message", [""])[0],
                                                           kind=query.get("kind", ["all"])[0], draft=draft))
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
            path = urlparse(self.path).path
            if path=='/_desktop/environment-check':
                if not self._personal_form_size_ok():return
                from .environment_settings import check_or_bind_runtime
                from .personal_plan_update import gate_for
                form=self._form_data();experiment=form.get('experiment_id',[''])[0]
                gate=gate_for(experiment)
                if not gate.acquire(blocking=False):
                    self._send_json({'ok':False,'message':'설정 갱신이 끝난 뒤 다시 점검하세요.'},status=409);return
                try:
                    with registration_lock:
                        checked=check_or_bind_runtime(experiment,form.get('trial_id',[''])[0],form.get('python',[''])[0],bind=form.get('environment_action')==['bind'])
                    self._redirect('/?'+urlencode({'competition':experiment,'details':'1'})+'#execution-environment-settings')
                except (ValueError,OSError,KeyError) as error:
                    self._personal_experiment_page(experiment,error=str(error))
                finally:gate.release()
                return
            if path == '/_desktop/evaluation-suggest':
                if not self._personal_form_size_ok():
                    return
                from .evaluation_settings import suggest
                self._send_json(suggest({k: v[0] for k, v in self._form_data().items() if v}))
                return
            if path == "/_desktop/personal-experiment":
                self._personal_experiment_action()
                return
            if path == "/_desktop/personal-draft":
                self._personal_draft_action()
                return
            if path == "/_desktop/personal-upload":
                self._personal_upload_action()
                return
            if path == "/_desktop/registration-analyze":
                from .web_app import analyze_new_experiment_from_form, new_experiment_panel

                if not self._personal_form_size_ok():
                    return
                try:
                    settings, message = analyze_new_experiment_from_form(self._form_data())
                    self._send_json({"ok": settings is not None, "message": message,
                                     "html": new_experiment_panel(settings) if settings else ""})
                except (ValueError, OSError) as error:
                    self._send_json({"ok": False, "message": str(error)}, status=400)
                return
            if path in {'/_desktop/paper-draft','/_desktop/paper-create','/_desktop/paper-upload'}:
                self._paper_editor_action(path)
                return
            if path == "/_desktop/personal-dataset":
                self._personal_dataset_action()
                return
            if path == "/_desktop/personal-settings":
                self._personal_settings_action()
                return
            if path == '/_desktop/personal-plan-refresh':
                from .personal_plan_update import request_update
                if not self._personal_form_size_ok():
                    return
                experiment_id = self._form_data().get('experiment_id', [''])[0]
                try:
                    request_update(experiment_id)
                except (ValueError, OSError) as error:
                    self._personal_experiment_page(experiment_id, settings_form={}, error=str(error))
                    return
                self._redirect('/?' + urlencode({'competition':experiment_id, 'details':'1'}))
                return
            if path == "/_desktop/personal-prepare":
                from .personal_runtime import prepare_personal_runtime
                from .state_db_sync import sync_competition_state_db
                from .web_app import _invalidate_experiments_cache

                if not self._personal_form_size_ok():
                    return
                form = self._form_data()
                experiment_id = form.get('experiment_id', [''])[0]
                try:
                    with registration_lock:
                        prepared = prepare_personal_runtime(experiment_id, python=form.get('python', [''])[0] or None)
                        if prepared['status'] != 'ready':
                            raise ValueError('실행 준비 확인이 필요합니다: ' + ', '.join(prepared['issues']))
                        sync_competition_state_db(experiment_id)
                        _invalidate_experiments_cache()
                except (ValueError, OSError, sqlite3.Error) as error:
                    self._personal_experiment_page(experiment_id, settings_form={}, error=str(error))
                    return
                self._redirect('/?' + urlencode({'competition': experiment_id}))
                return
            if path == "/_desktop/paper-action":
                self._paper_action()
                return
            if self._private_route(path):
                self.send_error(404)
                return
            super().do_POST()

        def _personal_experiment_page(self, experiment_id, *, dataset_form=None, settings_form=None, error=""):
            from .desktop_view import render_personal_registration
            from .personal_experiment import (
                FIRST_TRIAL, build_dataset_followup_plan, build_settings_plan, draft_values, load_datasets, dataset_registry,
                load_registration, load_settings_history, next_settings_trial,
            )

            with registration_lock:
                plan = load_registration(experiment_id)
                if plan is None:
                    self.send_error(404)
                    return
                values = draft_values(experiment_id, plan)
                datasets = load_datasets(experiment_id)
                target, source = next_settings_trial(experiment_id)
                history = load_settings_history(experiment_id, plan) if plan["status"] == "planned" else []
            current_settings = history[-1]["settings"] if history else None
            from .personal_plan_update import public_status
            from .execution_profile import load_execution_profile
            from .cli_app import load_json
            from .paths import competition_dir
            environment = load_json(competition_dir(experiment_id) / 'personal_environment.json')
            if not environment.get('python'):
                try:
                    environment['python'] = load_execution_profile(experiment_id).get('python', '')
                except (OSError, ValueError):
                    pass
            self._send_html(render_personal_registration(
                values, experiment_id=experiment_id, plan=plan, saved=True, datasets=datasets,
                followup=build_dataset_followup_plan(plan, datasets, settings=current_settings, comparison_trial_id=source),
                allow_baseline=target == FIRST_TRIAL, dataset_form=dataset_form,
                dataset_error=error if dataset_form is not None else "",
                settings_history=history, settings_plan=build_settings_plan(history, target),
                settings_target=target, settings_form=settings_form, settings_error=error if settings_form is not None else "",
                data_revision=dataset_registry(experiment_id).get('revision', 0),
                plan_status=public_status(experiment_id) if history else {}, environment=environment,
            ), status=400 if error else 200)

        def _personal_settings_action(self):
            from .personal_experiment import save_settings_revision

            if not self._personal_form_size_ok():
                return
            form = self._form_data()
            experiment_id = form.get("experiment_id", [""])[0]
            try:
                with registration_lock:
                    python = (form.get('python') or [''])[0].strip().strip('"')
                    if python and not Path(python).is_file():
                        raise ValueError('학습용 Python 경로를 확인하세요.')
                    save_settings_revision(experiment_id, form)
                    if python:
                        from .cli_app import save_json_atomic
                        from .paths import competition_dir
                        save_json_atomic(competition_dir(experiment_id) / 'personal_environment.json', {'python':python})
                from .personal_plan_update import request_update
                request_update(experiment_id)
            except (ValueError, OSError, sqlite3.Error) as error:
                self._personal_experiment_page(experiment_id, settings_form=form, error=str(error))
                return
            self._redirect("/?" + urlencode({"competition": experiment_id, "details": "1"}) + "#personal-settings")

        def _personal_dataset_action(self):
            from .personal_experiment import add_dataset, dataset_values, edit_dataset

            if not self._personal_form_size_ok():
                return
            form = self._form_data()
            experiment_id = form.get("experiment_id", [""])[0]
            values = dataset_values(form)
            try:
                with registration_lock:
                    if form.get('dataset_action'):
                        edit_dataset(experiment_id, form)
                    else:
                        add_dataset(experiment_id, values)
                from .personal_plan_update import request_update
                request_update(experiment_id)
            except (ValueError, OSError, sqlite3.Error) as error:
                self._personal_experiment_page(experiment_id, dataset_form={**values, 'dataset_id':form.get('dataset_id', [''])[0]}, error=str(error))
                return
            self._redirect("/?" + urlencode({"competition": experiment_id, "details": "1"}) + "#personal-datasets")

        def _personal_form_size_ok(self):
            try:
                if 0 < int(self.headers.get("Content-Length", "0")) <= 64 * 1024:
                    return True
            except ValueError:
                pass
            self.send_error(400, "Invalid form size")
            return False

        def _personal_upload_action(self):
            from uuid import uuid4
            from zipfile import BadZipFile
            from .personal_experiment import add_dataset, can_add_baseline_input, load_registration
            from .paths import competition_dir
            from .web_app import parse_multipart_files, save_uploaded_files

            query = parse_qs(urlparse(self.path).query)
            experiment_id = query.get("experiment_id", [""])[0]
            try:
                plan = load_registration(experiment_id)
                if plan is None:
                    raise ValueError("데이터를 첨부할 개인 실험 초안을 먼저 저장하세요.")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("첨부할 파일을 선택하세요.")
                files = parse_multipart_files(self.headers.get("Content-Type", ""), self.rfile.read(length))
                if not files:
                    raise ValueError("첨부할 파일을 선택하세요.")
                target = competition_dir(experiment_id) / "uploaded_data" / uuid4().hex
                result = save_uploaded_files(files, target)
                if not result["saved"]:
                    raise ValueError("저장할 수 있는 파일이 없습니다. ZIP 파일과 압축 내용을 확인하세요.")
                if query.get("context") == ["registration"]:
                    with registration_lock:
                        scope = "baseline" if can_add_baseline_input(experiment_id) else "followup"
                        add_dataset(experiment_id, {
                            "name": ", ".join(Path(name.replace('\\', '/')).name for name, _ in files),
                            "path": str(target), "scope": scope,
                            "description": plan["registration"].get("data_description") or "등록 시 첨부한 데이터. 실험의 데이터셋 설명에 따라 사용한다.",
                        })
                self._send_json({**result, "path": str(target)})
            except (ValueError, OSError, sqlite3.Error, BadZipFile, RuntimeError) as error:
                self._send_json({"ok": False, "message": str(error)}, status=400)

        def _personal_draft_action(self):
            from .personal_experiment import registration_values, save_input_draft
            from .state_db_sync import sync_competition_state_db
            from .web_app import _invalidate_experiments_cache

            if not self._personal_form_size_ok():
                return
            form = self._form_data()
            try:
                experiment_id = form.get("experiment_id", [""])[0]
                with registration_lock:
                    draft = save_input_draft(experiment_id, registration_values(form), int(form.get("input_revision", ["0"])[0]))
                    sync_competition_state_db(experiment_id)
                    _invalidate_experiments_cache()
                self._send_json({"ok": True, "experiment_id": experiment_id, "input_revision": draft["input_revision"]})
            except (ValueError, OSError, sqlite3.Error) as error:
                self._send_json({"ok": False, "message": str(error)}, status=400)

        def _personal_experiment_action(self):
            from .desktop_view import render_personal_registration
            from .personal_experiment import build_first_plan, load_datasets, registration_values, save_input_draft, save_registration
            from uuid import uuid4
            from .state_db_sync import sync_competition_state_db
            from .web_app import _invalidate_experiments_cache

            if not self._personal_form_size_ok():
                return
            form = self._form_data()
            values = registration_values(form)
            experiment_id = form.get("experiment_id", [""])[0]
            action = form.get("action", ["preview"])[0]
            try:
                if action == "preview":
                    experiment_id = experiment_id or f"personal-{uuid4().hex}"
                    with registration_lock:
                        draft = save_input_draft(experiment_id, values, int(form.get("input_revision", ["0"])[0]) + 1)
                        values["_input_revision"] = str(draft["input_revision"])
                        sync_competition_state_db(experiment_id)
                        _invalidate_experiments_cache()
                plan = build_first_plan(values)
                if action == "preview":
                    plan["input_revision"] = draft["input_revision"]
                    plan["datasets"] = load_datasets(experiment_id)
                    with registration_lock:
                        save_registration(values, plan, confirm=False, experiment_id=experiment_id)
                        sync_competition_state_db(experiment_id)
                        _invalidate_experiments_cache()
                if action in {"draft", "confirm"}:
                    with registration_lock:
                        experiment_id = save_registration(values, plan, confirm=action == "confirm", experiment_id=experiment_id)
                        sync_competition_state_db(experiment_id)
                        _invalidate_experiments_cache()
                    preparation_error = ''
                    if action == 'confirm':
                        from .personal_runtime import prepare_personal_runtime
                        try:
                            with registration_lock:
                                prepare_personal_runtime(experiment_id)
                                sync_competition_state_db(experiment_id)
                                _invalidate_experiments_cache()
                        except (ValueError, OSError) as error:
                            preparation_error = str(error)
                    if self.headers.get("X-Registration-Modal") == "1":
                        self._send_json({"ok": True, "competition": experiment_id, "title": values["title"],
                                         "status": "planned" if action == "confirm" else "draft",
                                         "preparation_error": preparation_error})
                    else:
                        self._redirect("/?" + urlencode({"competition": experiment_id}))
                    return
                if action != "preview":
                    raise ValueError("알 수 없는 등록 요청입니다.")
            except (ValueError, OSError, sqlite3.Error) as error:
                self._send_html(render_personal_registration(values, experiment_id=experiment_id, error=str(error)), status=400)
                return
            self._send_html(render_personal_registration(values, experiment_id=experiment_id, plan=plan))

        def _paper_editor_action(self,path):
            from .paper_request_editor import save_draft,create_request,upload_pdfs
            from .paper_modal import public_draft
            try:
                if path=='/_desktop/paper-upload':
                    from .web_app import parse_multipart_files
                    competition = parse_qs(urlparse(self.path).query).get('competition',[''])[0]
                    length = int(self.headers.get('Content-Length','0'))
                    if not 0 < length <= 64*1024*1024+64*1024:
                        raise ValueError('PDF는 합계 64MB 이내로 첨부하세요.')
                    files = parse_multipart_files(self.headers.get('Content-Type',''),self.rfile.read(length))
                    self._send_json({'ok':True,'draft':public_draft(upload_pdfs(competition,files))})
                    return
                if not self._personal_form_size_ok(): return
                form = self._form_data(); competition = form.get('competition',[''])[0]
                if path=='/_desktop/paper-create':
                    key,draft = create_request(competition,form)
                    from .paper_proposal import worker_command, proposal_path, available_actions
                    record = json.loads(proposal_path(competition,key).read_text(encoding='utf-8'))
                    try:
                        worker_command(competition,key,'prepare')
                        prepare_available = True
                    except ValueError:
                        prepare_available = False
                    self._send_json({'ok':True,'proposal':key,'draft':public_draft(draft),
                                     'can_prepare':'prepare' in available_actions(record),
                                     'prepare_available':prepare_available,'busy':paper_lock.locked()})
                else:
                    self._send_json({'ok':True,'draft':public_draft(save_draft(competition,form))})
            except (ValueError,OSError,KeyError,TypeError) as error:
                self._send_json({'ok':False,'message':str(error)},status=400)

        def _paper_action(self):
            from .paper_proposal import proposal_path, select_candidate, worker_command

            if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            try:
                if not 0 < int(self.headers.get("Content-Length", "0")) <= 2048:
                    raise ValueError
                form = self._form_data()
                competition, key, action = (form[name][0] for name in ("competition", "proposal", "action"))
                record = json.loads(proposal_path(competition, key).read_text(encoding="utf-8"))
                if record["competition"] != competition or record["id"] != key:
                    raise ValueError
                if action == 'revoke_pre_authorization':
                    # A local, process-wide setting unrelated to this proposal's worker;
                    # never block it behind the subprocess lock so "cancel anytime" holds
                    # even while a request is running.
                    from .paper_pre_authorization import revoke
                    revoke(competition)
                    if self.headers.get('X-Paper-Modal') == '1':
                        self._send_json({'ok': True, 'proposal': key})
                        return
                    self._redirect("/paper-review?" + urlencode({"competition": competition, "proposal": key}))
                    return
                from .paper_proposal import available_actions
                if action not in {'sync_outcome','research_hold','research_unhold'} and action not in available_actions(record):
                    raise ValueError('현재 처리 단계에서 사용할 수 없는 동작입니다.')
                if action in {'resume','continue'}:
                    from .paper_run_status import health
                    state=health(record)
                    if not state['resumable']:
                        self._send_json({'ok':False,'message':'입력 초과·예산·중단 원인이 해결되지 않았습니다. 중단 원인을 확인하거나 입력을 재구성해 주세요.'},status=409)
                        return
                if record.get('research_hold') and action not in {'research_unhold','sync_outcome'}:
                    self._send_json({'ok':False,'message':'보류를 해제한 뒤 작업을 선택하세요.'},status=409)
                    return
                if action == "investigate" and form.get("consent") != ["yes"]:
                    raise ValueError
                pre_authorize_requested = action == "investigate" and form.get("pre_authorize") == ["yes"]
                if action in {'research_hold','research_unhold'} and record.get('mode')!='autonomous':raise ValueError('검색 기록을 확인하세요.')
                local_action = action in {"adopt", "keep_plan", "sync_outcome",'research_hold','research_unhold'} or (action=='skip' and record.get('origin')=='researcher')
                if not local_action:
                    command, environment = worker_command(competition, key, action)
            except (ValueError, OSError, KeyError):
                self._send_html("<p>요청 또는 로컬 논문 서비스 설정을 확인해 주세요.</p>", status=400)
                return
            if not paper_lock.acquire(blocking=False):
                self._send_html("<p>다른 논문 요청을 처리 중입니다. 잠시 후 새로고침하세요.</p>", status=409)
                return
            destination = "/paper-review?" + urlencode({"competition": competition, "proposal": key})
            if local_action:
                try:
                    if action == "sync_outcome":
                        from .paper_result_bridge import sync_trial_outcome
                        from .paper_proposal import proposal_path

                        packet_file = proposal_path(competition, key).parent.parent / "outbox" / (record["planning_trial"] + ".json")
                        packet = json.loads(packet_file.read_text(encoding="utf-8"))
                        sync_trial_outcome(competition, record["planning_trial"],
                                           failed=packet["status"] == "user_reported_failed", reason=packet["note"])
                    elif action in {'research_hold','research_unhold'}:
                        from .paper_proposal import _write
                        _write(proposal_path(competition,key),dict(record,research_hold=action=='research_hold'))
                    elif action=='skip' and record.get('origin')=='researcher':
                        from .paper_proposal import _write
                        _write(proposal_path(competition,key),dict(record,status='skipped'))
                    elif action=='adopt' and record.get('origin')=='researcher':
                        from .paper_request_editor import adopt_manual
                        adopt_manual(competition,key)
                    else:
                        select_candidate(competition, key, action)
                except (ValueError,OSError,KeyError,TypeError) as error:
                    self._send_json({'ok':False,'message':str(error)},status=400)
                    return
                finally:
                    paper_lock.release()
                if self.headers.get('X-Paper-Modal')=='1':
                    self._send_json({'ok':True,'proposal':key})
                    return
                self._redirect(destination)
                return

            if action == 'investigate':
                # Set explicitly (true or false) on every submission, read fresh under the
                # lock, so a stale flag from an earlier aborted/unchecked attempt can never
                # leak into this one. A failure here must release the lock, or every later
                # action on this competition keeps returning 409 until the app restarts.
                try:
                    from .paper_proposal import _write
                    from .paper_pre_authorization import generation as pre_authorization_generation
                    fresh = json.loads(proposal_path(competition, key).read_text(encoding='utf-8'))
                    _write(proposal_path(competition, key), dict(fresh, pending_pre_authorize=pre_authorize_requested,
                           pending_pre_authorize_generation=pre_authorization_generation(competition)))
                except (OSError, ValueError, KeyError) as error:
                    paper_lock.release()
                    self._send_json({'ok': False, 'message': '요청 상태를 기록하지 못했습니다. 다시 시도해 주세요.'}, status=400)
                    return

            def worker():
                from .paper_proposal import record_worker_error

                try:
                    result = subprocess.run(command, env=environment, capture_output=True,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    if result.returncode:
                        record_worker_error(competition, key)
                    elif record.get('mode')=='autonomous' and action in {'approve','draft'}:
                        from .paper_request_editor import adopt_manual
                        from .paper_proposal import proposal_path,_write
                        latest=json.loads(proposal_path(competition,key).read_text(encoding='utf-8'))
                        if latest.get('status')=='completed':
                            if not latest.get('draft'):
                                draft_command,draft_environment=worker_command(competition,key,'draft')
                                drafted=subprocess.run(draft_command,env=draft_environment,capture_output=True,
                                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                                if drafted.returncode:raise ValueError('검토안 준비 기록을 확인하세요.')
                            try:adopt_manual(competition,key)
                            except (ValueError,OSError,KeyError,TypeError) as error:
                                latest=json.loads(proposal_path(competition,key).read_text(encoding='utf-8'))
                                _write(proposal_path(competition,key),dict(latest,adoption_error=str(error)))
                except (OSError,ValueError) as error:
                    record_worker_error(competition,key,detail=f'{type(error).__name__}: {str(error)[:600]}')
                finally:
                    paper_lock.release()

            threading.Thread(target=worker, daemon=True).start()
            if self.headers.get('X-Paper-Modal')=='1':
                self._send_json({'ok':True,'proposal':key,'started':True})
                return
            self._redirect(destination)

        def _execution_update(self, snapshot, trial_version):
            update = super()._execution_update(snapshot, trial_version)
            # The desktop progress endpoint owns selection and polling. The
            # shared status poll must not overwrite a deliberately chosen history.
            update.pop('progress_panel',None)
            if "trials" in update:
                from bs4 import BeautifulSoup
                from .desktop_view import decorate_personal_trial_list

                fragment = BeautifulSoup(update["trials"], "html.parser")
                from .personal_experiment import load_registration
                personal = bool(load_registration(str(snapshot.get('competition') or '')))
                if personal:
                    for submit in fragment.select('[data-submit-trial]'):
                        submit.decompose()
                decorate_personal_trial_list(fragment, personal=personal,
                                             competition=str(snapshot.get('competition') or ''))
                update["trials"] = str(fragment)
                if personal:
                    # Same refresh cadence as the trial list: a newly
                    # completed trial is exactly when there is a new
                    # class-level report (or model compute record) to show,
                    # so recompute these then and not on every idle poll.
                    from .trial_class_comparison import render_class_comparison
                    from .trial_compute_view import render_model_compute
                    competition = str(snapshot.get('competition') or '')
                    update["class_comparison"] = render_class_comparison(competition)
                    update["model_compute"] = render_model_compute(competition)
            return update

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
    from .personal_experiment import write_first_plan_document
    for saved_plan in (root / 'experiments').glob('personal-*/trial_001/personal_plan.json'):
        write_first_plan_document(saved_plan.parent.parent.name)
        from .personal_plan_update import resume_update
        resume_update(saved_plan.parent.parent.name)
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

    def confirm_exit():
        state = cli_app._reconcile_dead_loop_process(cli_app.load_json(cli_app.loop_state_path()))
        def choose():
            answer = ctypes.windll.user32.MessageBoxW(window.native.Handle.ToInt32(),
                "실험이 실행 중입니다.\n\n예: 현재 회차 후 중단을 요청하고 앱 종료\n아니오: 실험은 계속하고 앱만 종료\n취소: 종료 취소",
                "실험 실행 중", 3 | 0x20 | 0x200 | 0x10000)
            return {6: "stop", 7: "continue", 2: "cancel"}.get(answer, "cancel")
        return close_decision(state, choose, cli_app.request_experiment_stop)

    if options.verify_window:
        def verify():
            result = window.evaluate_js("({title:document.title,heading:document.querySelector('h1')?.innerText,forbidden:document.querySelectorAll('a[href^=\"/announcements\"],a[href^=\"/admin/\"],#qa-fab').length,overflow:Math.max(0,document.documentElement.scrollWidth-innerWidth),url:location.pathname})")
            result["registration_types"] = window.evaluate_js("""(() => {
                const selector = document.getElementById('personal-registration-type');
                if (!selector) return null;
                const personal = document.querySelector('[data-registration-personal]');
                const competition = document.querySelector('[data-registration-competition]');
                const observations = {};
                for (const type of ['', 'local_research', 'kaggle', 'dacon']) {
                    selector.value = type;
                    selector.dispatchEvent(new Event('change'));
                    observations[type || 'unselected'] = {
                        personal: getComputedStyle(personal).display !== 'none',
                        competition: getComputedStyle(competition).display !== 'none',
                        platform: competition.querySelector('[name="platform"]').value,
                    };
                }
                return observations;
            })()""")
            options.verify_window.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            window.destroy()
        window.events.loaded += verify
    else:
        from .desktop_tray import attach_tray

        def install_tray():
            icon = Path(__file__).parent / "assets" / "desktop" / "app.ico"
            attach_tray(window.native, icon, confirm_exit)

        window.events.before_show += install_tray
    try:
        webview.start(gui="edgechromium", private_mode=True, storage_path=str(root / "window_cache"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
