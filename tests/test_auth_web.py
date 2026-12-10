import http.client
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode
from urllib.parse import unquote_plus
from unittest.mock import patch

from research_agent import web_app
from research_agent import qa_bot


class _QuietAuthHandler(web_app.ResearchAgentHandler):
    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler signature
        pass


class LocalAuthWebTest(unittest.TestCase):
    def setUp(self):
        web_app._invalidate_experiments_cache()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.env_patch = patch.dict(
            "os.environ",
            {
                "RESEARCH_AGENT_AUTH_ENABLED": "1",
                "RESEARCH_AGENT_AUTH_DB": str(Path(self.temporary.name) / "auth.sqlite3"),
                "RESEARCH_AGENT_ADMIN_NAME": "운영자",
                "RESEARCH_AGENT_ADMIN_PASSWORD": "admin-password",
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietAuthHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 5)
        self.addCleanup(self.server.shutdown)

    def request(self, method: str, path: str, *, form=None, cookie: str = ""):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=10)
        body = urlencode(form or {}) if form is not None else None
        headers = {}
        if form is not None:
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        if cookie:
            headers["Cookie"] = cookie
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read().decode("utf-8")
        result = response.status, dict(response.getheaders()), payload
        connection.close()
        return result

    def signup(self, name: str = "민수", password: str = "sample-password"):
        return self.request(
            "POST",
            "/signup",
            form={"name": name, "password": password, "password_confirm": password},
        )

    def login(self, name: str = "민수", password: str = "sample-password"):
        return self.request("POST", "/login", form={"name": name, "password": password})

    def signup_and_login(self, name: str = "민수", password: str = "sample-password"):
        self.assertEqual(303, self.signup(name, password)[0])
        status, headers, _ = self.login(name, password)
        self.assertEqual(303, status)
        return headers["Set-Cookie"].split(";", 1)[0]

    def test_operator_temporary_password_is_scoped_expires_and_revokes_sessions(self):
        cookie = self.signup_and_login("복구 사용자")
        user_id = web_app.LocalAuthStore().authenticate("복구 사용자", "sample-password")["user_id"]
        status, headers, _ = self.login("운영자", "admin-password")
        self.assertEqual(303, status)
        admin_cookie = headers["Set-Cookie"].split(";", 1)[0]
        issue_path = "/admin/operator/temporary-password"
        self.assertEqual(403, self.request("POST", issue_path, form={}, cookie=cookie)[0])
        self.assertEqual(403, self.request("POST", issue_path, form={}, cookie=admin_cookie)[0])
        _, _, listing = self.request("GET", "/admin/operator?view=users", cookie=admin_cookie)
        issue_form = {"csrf": re.search(r'name="csrf" value="([^"]+)"', listing)[1], "user_id": user_id}

        def issue():
            status, headers, body = self.request("POST", issue_path, form=issue_form, cookie=admin_cookie)
            self.assertEqual(200, status)
            self.assertIn("no-store", headers["Cache-Control"])
            return re.search(r"<code>([^<]+)</code>", body)[1]

        first = issue()
        with closing(sqlite3.connect(web_app.LocalAuthStore().db_path)) as connection, connection:
            expiration = connection.execute(
                "SELECT temporary_expires FROM password_recovery WHERE user_id = ?", (user_id,),
            ).fetchone()[0]
            self.assertAlmostEqual(24 * 60 * 60, expiration - time.time(), delta=10)
            connection.execute("UPDATE password_recovery SET temporary_expires = 0 WHERE user_id = ?", (user_id,))
        self.assertEqual(400, self.login("복구 사용자", first)[0])

        temporary = issue()
        status, headers, _ = self.login("복구 사용자", temporary)
        self.assertEqual(303, status)
        self.assertEqual("/account/reset", headers["Location"])
        reset_cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertEqual(303, self.request("GET", "/experiments", cookie=reset_cookie)[0])
        self.assertEqual(200, self.request("GET", "/account/recovery-settings", cookie=cookie)[0])
        _, _, form = self.request("GET", "/account/reset", cookie=reset_cookie)
        reset = {
            "csrf": re.search(r'name="csrf" value="([^"]+)"', form)[1],
            "password": "new-sample-password",
            "password_confirm": "new-sample-password",
        }
        self.assertEqual(303, self.request("POST", "/account/reset", form=reset, cookie=reset_cookie)[0])
        self.assertEqual(400, self.request("POST", "/account/reset", form=reset, cookie=reset_cookie)[0])
        self.assertEqual(303, self.request("GET", "/account/recovery-settings", cookie=cookie)[0])
        self.assertEqual(400, self.login("복구 사용자", temporary)[0])
        self.assertEqual(400, self.login("복구 사용자", "sample-password")[0])
        self.assertEqual(303, self.login("복구 사용자", "new-sample-password")[0])

    def test_recovery_answer_requires_enrollment_and_limits_wrong_attempts(self):
        cookie = self.signup_and_login("복구 사용자")
        _, _, settings = self.request("GET", "/account/recovery-settings", cookie=cookie)
        answer = "long private recovery phrase"
        setup = {"csrf": re.search(r'name="csrf" value="([^"]+)"', settings)[1], "answer": answer}
        self.assertEqual(400, self.request("POST", "/account/recovery-settings", form=setup, cookie=cookie)[0])
        setup["current_password"] = "sample-password"
        self.assertEqual(200, self.request("POST", "/account/recovery-settings", form=setup, cookie=cookie)[0])

        _, headers, page = self.request("GET", "/account/recover")
        recovery_cookie = headers["Set-Cookie"].split(";", 1)[0]
        form = {
            "csrf": re.search(r'name="csrf" value="([^"]+)"', page)[1],
            "name": "복구 사용자",
            "password": "new-sample-password",
            "password_confirm": "new-sample-password",
        }
        self.assertEqual(403, self.request("POST", "/account/recover", form=form | {"answer": answer})[0])
        for _ in range(5):
            wrong = form | {"answer": "wrong recovery phrase"}
            self.assertEqual(400, self.request("POST", "/account/recover", form=wrong, cookie=recovery_cookie)[0])
        correct = form | {"answer": answer}
        self.assertEqual(400, self.request("POST", "/account/recover", form=correct, cookie=recovery_cookie)[0])
        with closing(sqlite3.connect(web_app.LocalAuthStore().db_path)) as connection, connection:
            connection.execute("UPDATE password_recovery SET locked_until = 1")
        self.assertEqual(303, self.request("POST", "/account/recover", form=correct, cookie=recovery_cookie)[0])
        self.assertEqual(303, self.request("GET", "/account/recovery-settings", cookie=cookie)[0])
        self.assertEqual(400, self.login("복구 사용자", "sample-password")[0])
        self.assertEqual(303, self.login("복구 사용자", "new-sample-password")[0])

    def test_protected_page_redirects_to_login_and_api_returns_unauthorized(self):
        status, headers, _ = self.request("GET", "/")
        self.assertEqual(303, status)
        self.assertEqual("/login?next=%2F", headers["Location"])

        status, _, payload = self.request("GET", "/api/status")
        self.assertEqual(401, status)
        self.assertIn("로그인이 필요합니다", payload)

    def test_control_usage_requires_login_and_experiment_assignment(self):
        with patch.object(web_app, "render_control_history", return_value="usage") as render:
            self.assertEqual(401, self.request("GET", "/api/experiment-control?competition=demo")[0])
            cookie = self.signup_and_login()
            self.assertEqual(403, self.request("GET", "/api/experiment-control?competition=other", cookie=cookie)[0])
            render.assert_not_called()
            with patch.object(web_app.ResearchAgentHandler, "_can_edit_experiment", return_value=True), \
                 patch.object(web_app, "app_state", return_value={"snapshot": {"last_completed_trial": "trial_002"}}):
                status, _, body = self.request("GET", "/api/experiment-control?competition=demo", cookie=cookie)
            self.assertEqual(200, status)
            self.assertIn("usage", body)
            render.assert_called_once_with("demo", {"last_completed_trial": "trial_002"})

    def test_signup_page_and_login_page_render_real_forms(self):
        status, _, signup_html = self.request("GET", "/signup")
        self.assertEqual(200, status)
        self.assertIn('name="name"', signup_html)
        self.assertIn('name="password"', signup_html)
        self.assertIn('name="password_confirm"', signup_html)

        status, _, login_html = self.request("GET", "/login")
        self.assertEqual(200, status)
        self.assertIn("Research Agent", login_html)
        self.assertIn("로그인", login_html)
        self.assertIn('href="/signup"', login_html)

    def test_signup_login_cookie_and_logout_cover_the_browser_flow(self):
        status, headers, _ = self.signup()
        self.assertEqual(303, status)
        self.assertEqual("/login?created=1", headers["Location"])

        status, headers, _ = self.login()
        self.assertEqual(303, status)
        cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Lax", headers["Set-Cookie"])

        status, _, _ = self.request("GET", "/api/status", cookie=cookie)
        self.assertEqual(200, status)

        status, headers, _ = self.request("POST", "/logout", form={}, cookie=cookie)
        self.assertEqual(303, status)
        self.assertIn("Max-Age=0", headers["Set-Cookie"])

        status, _, _ = self.request("GET", "/api/status", cookie=cookie)
        self.assertEqual(401, status)

    def test_signup_rejects_password_mismatch_and_duplicate_name(self):
        status, _, payload = self.request(
            "POST",
            "/signup",
            form={"name": "민수", "password": "sample-password", "password_confirm": "different"},
        )
        self.assertEqual(400, status)
        self.assertIn("비밀번호가 일치하지 않습니다", payload)

        self.assertEqual(303, self.signup()[0])
        status, _, payload = self.signup(name="  민수  ")
        self.assertEqual(400, status)
        self.assertIn("이미 사용 중인 이름", payload)

    def test_preconfigured_admin_can_log_in_without_signing_up(self):
        status, headers, _ = self.login("운영자", "admin-password")

        self.assertEqual(303, status)
        self.assertIn("research_agent_auth=", headers["Set-Cookie"])

    def test_external_next_url_is_not_rendered_or_used(self):
        status, _, payload = self.request("GET", "/login?next=https%3A%2F%2Fevil.example")

        self.assertEqual(200, status)
        self.assertIn('name="next" value="/experiments"', payload)
        self.assertNotIn("evil.example", payload)

    def test_login_to_dashboard_links_still_opens_the_experiment_catalog(self):
        self.assertEqual(303, self.signup()[0])

        status, headers, _ = self.request(
            "POST",
            "/login",
            form={"name": "민수", "password": "sample-password", "next": "/?competition=demo"},
        )

        self.assertEqual(303, status)
        self.assertEqual("/experiments", headers["Location"])

    def test_notice_destination_survives_signup_and_login(self):
        path = "/announcements/" + "a" * 32
        status, headers, _ = self.request("GET", path)
        self.assertEqual(303, status)
        status, _, page = self.request("GET", headers["Location"])
        self.assertEqual(200, status)
        self.assertIn(f'name="next" value="{path}"', page)

        credentials = {"name": "민수", "password": "sample-password", "next": path}
        status, headers, _ = self.request(
            "POST", "/signup", form={**credentials, "password_confirm": "sample-password"}
        )
        self.assertEqual(303, status)
        status, _, page = self.request("GET", headers["Location"])
        self.assertEqual(200, status)
        self.assertIn(f'name="next" value="{path}"', page)
        status, headers, _ = self.request("POST", "/login", form=credentials)
        self.assertEqual(303, status)
        self.assertEqual(path, headers["Location"])

    def test_completed_example_is_available_to_regular_users(self):
        cookie = self.signup_and_login()
        status, _, catalog = self.request("GET", "/experiments", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('href="/examples/titanic"', catalog)
        status, _, example = self.request("GET", "/examples/titanic", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn("80.45%", example)
        self.assertIn("0.8044692737430168", example)
        self.assertNotIn("실험 제어", example)

    def test_dashboard_header_identifies_the_signed_in_user(self):
        html = web_app.render_home(
            {
                "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
                "experiments": [],
                "pending_requests": [],
            },
            current_user={"name": "운영자", "role": "admin"},
        )

        self.assertIn("운영자 · 운영자", html)
        self.assertIn('action="/logout"', html)

    def test_regular_user_reaches_dashboard_without_api_key_onboarding(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "demo")
        payload = {
            "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
            "experiments": [],
            "pending_requests": [],
        }

        with patch.object(web_app, "needs_onboarding", return_value=True):
            with patch.object(web_app, "app_state", return_value=payload):
                status, headers, html = self.request("GET", "/", cookie=cookie)

        self.assertEqual(303, status)
        self.assertIn("/experiments", headers["Location"])

    def test_unassigned_user_is_sent_to_experiment_catalog(self):
        cookie = self.signup_and_login()

        status, headers, _ = self.request("GET", "/", cookie=cookie)

        self.assertEqual(303, status)
        self.assertEqual(
            "/experiments?message=%EC%95%84%EC%A7%81+%EC%82%AC%EC%9A%A9+%EC%A4%91%EC%9D%B8+%EC%8B%A4%ED%97%98%EC%9D%B4+%EC%97%86%EC%8A%B5%EB%8B%88%EB%8B%A4.+%EC%8B%A4%ED%97%98+%EB%AA%A9%EB%A1%9D%EC%97%90%EC%84%9C+%EC%82%AC%EC%9A%A9%ED%95%A0+%EC%8B%A4%ED%97%98%EC%9D%84+%EC%B6%94%EA%B0%80%ED%95%B4+%EC%A3%BC%EC%84%B8%EC%9A%94.",
            headers["Location"],
        )

    def test_global_operator_qa_is_available_without_an_experiment_assignment(self):
        cookie = self.signup_and_login()
        user = web_app.LocalAuthStore().authenticate("민수", "sample-password")

        with patch.object(
            web_app,
            "qa_send_question",
            return_value={"ok": True, "message": "질문을 보냈습니다."},
        ) as send_question:
            status, _, payload = self.request(
                "POST",
                "/api/qa/send",
                form={"qa_question": "사용 방법을 알려주세요."},
                cookie=cookie,
            )

        self.assertEqual(200, status)
        self.assertIn("질문을 보냈습니다", payload)
        send_question.assert_called_once_with(
            "사용 방법을 알려주세요.", user_id=user["user_id"], user_name="민수"
        )

        status, _, catalog_html = self.request("GET", "/experiments", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('id="qa-fab"', catalog_html)
        self.assertIn("운영자 Q&amp;A", catalog_html)
        self.assertIn("사용 후기, 버그 제보", catalog_html)

    def test_operator_qa_hides_other_users_from_regular_users_and_shows_them_to_admin(self):
        user_cookie = self.signup_and_login()
        self.assertEqual(303, self.signup("지수", "sample-password")[0])
        _, admin_headers, _ = self.login("운영자", "admin-password")
        admin_cookie = admin_headers["Set-Cookie"].split(";", 1)[0]
        users = web_app.LocalAuthStore()
        minsu = users.authenticate("민수", "sample-password")
        jisoo = users.authenticate("지수", "sample-password")
        questions = [
            {"question_id": "mine", "question": "내 문의", "user_id": minsu["user_id"], "user_name": "민수", "answer": None},
            {"question_id": "other", "question": "다른 문의", "user_id": jisoo["user_id"], "user_name": "지수", "answer": "답변"},
        ]

        with patch.object(web_app, "qa_poll_replies", return_value={"ok": True}), patch.object(
            web_app, "qa_list_questions", return_value=questions
        ):
            status, _, regular_payload = self.request("GET", "/api/qa/list", cookie=user_cookie)
            status_admin, _, admin_payload = self.request("GET", "/api/qa/list", cookie=admin_cookie)

        self.assertEqual(200, status)
        self.assertEqual(200, status_admin)
        self.assertIn("내 문의", regular_payload)
        self.assertNotIn("다른 문의", regular_payload)
        self.assertNotIn("민수", regular_payload)
        self.assertIn("내 문의", admin_payload)
        self.assertIn("다른 문의", admin_payload)
        self.assertIn("민수", admin_payload)
        self.assertIn("지수", admin_payload)

    def test_operator_qa_unread_count_is_cleared_after_opening_the_panel(self):
        cookie = self.signup_and_login()
        user = web_app.LocalAuthStore().authenticate("민수", "sample-password")
        questions = [
            {"question_id": "answered", "question": "내 문의", "user_id": user["user_id"], "answer": "답변"},
        ]

        with patch.object(web_app, "qa_poll_replies", return_value={"ok": True}), patch.object(
            web_app, "qa_list_questions", return_value=questions
        ):
            status, _, unread_payload = self.request("GET", "/api/qa/unread", cookie=cookie)
            status_list, _, _ = self.request("GET", "/api/qa/list", cookie=cookie)
            status_after, _, after_payload = self.request("GET", "/api/qa/unread", cookie=cookie)

        self.assertEqual(200, status)
        self.assertIn('"unread_count": 1', unread_payload)
        self.assertEqual(200, status_list)
        self.assertEqual(200, status_after)
        self.assertIn('"unread_count": 0', after_payload)

    def test_qa_widget_and_dashboard_catalog_link_have_main_navigation_treatment(self):
        widget = web_app.qa_widget()
        self.assertIn('id="qa-unread-badge"', widget)
        page = web_app.render_home(
            {
                "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
                "experiments": [],
                "pending_requests": [],
            },
            current_user={"name": "민수", "role": "user"},
        )
        self.assertIn('class="primary-catalog-link" href="/experiments"', page)
        self.assertIn('class="catalog-v2-content dashboard-shell experiment-dashboard"', page)
        self.assertIn("--floating-action-bottom", page)

    def test_discord_operator_qa_prefix_contains_only_the_sender_name(self):
        self.assertEqual("**[민수]**\n", qa_bot._message_prefix("민수"))

    def test_execution_limit_is_shown_and_blocks_the_sixth_pilot_start(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "demo")
        payload = {
            "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
            "experiments": [],
            "pending_requests": [],
        }

        with patch.object(web_app, "pilot_test_mode", return_value=True):
            status, headers, _ = self.request(
                "POST", "/action", form={"action": "start", "competition": "demo", "trial_count": "1"}, cookie=cookie
            )
        self.assertEqual(303, status)
        self.assertIn("message=", headers["Location"])
        self.assertEqual(4, store.execution_quota_snapshot(user["user_id"])["remaining"])

        for _ in range(4):
            self.assertTrue(store.consume_execution_quota(user["user_id"], 1)["allowed"])
        with patch.object(web_app, "pilot_test_mode", return_value=True):
            status, headers, _ = self.request(
                "POST", "/action", form={"action": "start", "competition": "demo", "trial_count": "1"}, cookie=cookie
            )
        self.assertEqual(303, status)
        self.assertIn("message=", headers["Location"])
        self.assertEqual(0, store.execution_quota_snapshot(user["user_id"])["remaining"])

        with patch.object(web_app, "app_state", return_value=payload):
            status, _, html = self.request("GET", "/?competition=demo", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn("오늘 실행", html)
        self.assertIn("남은 0회", html)

    def test_failed_real_start_does_not_consume_execution_quota(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "demo")

        with patch.object(web_app, "pilot_test_mode", return_value=False), patch.object(
            web_app, "start_from_form", return_value="실행 프로필이 아직 없습니다."
        ):
            status, _, _ = self.request(
                "POST", "/action", form={"action": "start", "competition": "demo", "trial_count": "1"}, cookie=cookie
            )

        self.assertEqual(303, status)
        self.assertEqual(0, store.execution_quota_snapshot(user["user_id"])["used"])

    def test_exhausted_aws_quota_reopens_control_with_notice_without_launching(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "demo")
        self.assertTrue(store.consume_execution_quota(user["user_id"], 5)["allowed"])
        payload = {"snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
                   "experiments": [], "pending_requests": []}
        with patch.object(web_app, "aws_deployment_mode", return_value=True), \
             patch.object(web_app, "validate_aws_path_readiness", return_value={"status": "ready"}), \
             patch.object(web_app, "start_aws_experiment") as launch:
            status, headers, _ = self.request("POST", "/action", cookie=cookie,
                form={"action": "start", "competition": "demo", "trial_count": "1"})
            self.assertEqual(status, 303)
            self.assertIn("start_error=", headers["Location"])
            launch.assert_not_called()
            with patch.object(web_app, "app_state", return_value=payload):
                status, _, html = self.request("GET", headers["Location"], cookie=cookie)
        self.assertEqual(status, 200)
        self.assertIn('id="control-modal" >', html)
        self.assertIn("오늘 일일 실험 한도(5회)를 모두 사용했습니다.", html)
        self.assertIn('role="alert"', html)
        self.assertIn('form="start-experiment-form">시작</button>', html)
        self.assertEqual(store.execution_quota_snapshot(user["user_id"])["used"], 5)

    def test_experiment_catalog_v2_has_sidebar_and_registered_users(self):
        cookie = self.signup_and_login()
        self.assertEqual(303, self.signup("지수", "sample-password")[0])
        experiments = [{"competition": "demo", "topic": "Demo", "state": "ready"}]
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "demo")
        store.record_catalog_activity("experiment_registered", user["name"], "demo")

        with patch.object(web_app, "load_experiments", return_value=experiments):
            status, _, html = self.request("GET", "/experiments", cookie=cookie)

        self.assertEqual(200, status)
        self.assertIn('class="catalog-v2-sidebar"', html)
        self.assertIn('class="catalog-v2-brand"', html)
        self.assertIn("Research Agent", html)
        self.assertIn("등록된 사용자", html)
        self.assertIn("2명", html)
        self.assertIn("민수", html)
        self.assertIn("지수", html)
        users_section = html.split('aria-labelledby="registered-users-title"', 1)[1].split("</section>", 1)[0]
        self.assertIn("사용 중", users_section)
        self.assertIn("실험 선택 전", users_section)
        self.assertIn('class="catalog-v2-open" href="/?competition=demo"', html)
        self.assertIn('class="catalog-v2-row ready"', html)
        self.assertIn('class="catalog-v2-activity"', html)
        self.assertIn("민수님", html)
        self.assertIn("등록했습니다.", html)
        self.assertIn('class="catalog-v2-add-experiment"', html)
        self.assertIn('data-open-modal="new-experiment-modal"', html)
        self.assertNotIn('>실험 관리 &#8594;<', html)
        self.assertIn('class="my-experiments-menu"', html)
        self.assertNotIn('class="catalog-v2-arrow"', html)
        self.assertNotIn(">상세 보기<", html)

    def test_catalog_new_experiment_analysis_stays_on_catalog_page(self):
        cookie = self.signup_and_login()
        settings = {
            "competition": "new-demo",
            "topic": "새 실험",
            "description": "새 실험 설명",
            "platform": "kaggle",
        }
        with patch.object(web_app, "analyze_new_experiment_from_form", return_value=(settings, "분석 완료")):
            status, _, html = self.request(
                "POST",
                "/manage/experiment",
                form={"action": "new_experiment_analyze", "description": "새 실험 설명"},
                cookie=cookie,
            )

        self.assertEqual(200, status)
        self.assertIn('class="catalog-v2-sidebar"', html)
        self.assertIn('id="new-experiment-modal"', html)
        self.assertIn("분석 완료", html)
        self.assertIn('action="/manage/experiment"', html)
        self.assertIn('data-success-path="/experiments"', html)

    def test_access_admin_is_management_only(self):
        _, headers, _ = self.login("운영자", "admin-password")
        cookie = headers["Set-Cookie"].split(";", 1)[0]

        status, _, html = self.request("GET", "/admin/access", cookie=cookie)

        self.assertEqual(200, status)
        self.assertIn('class="catalog-v2-shell access-admin-shell"', html)
        self.assertIn('class="catalog-v2-sidebar"', html)
        self.assertIn('class="catalog-v2-brand"', html)
        self.assertIn("Research Agent", html)
        self.assertIn("사용자 배정과 등록된 실험을 확인하고 정리할 수 있습니다.", html)
        self.assertNotIn('id="new-experiment-register-form"', html)
        self.assertNotIn("새 실험 등록", html)

    def test_operator_qa_fab_uses_two_line_round_label(self):
        widget = web_app.qa_widget()

        self.assertIn('<span>운영자</span><span>Q&amp;A</span>', widget)
        page_css = web_app.page(title="test", body="").split("<style>", 1)[1].split("</style>", 1)[0]
        self.assertIn(".qa-fab", page_css)
        self.assertIn("width: 58px", page_css)
        self.assertIn("border-radius: 50%", page_css)

    def test_floating_chat_and_qa_widgets_fit_the_available_viewport(self):
        page_html = web_app.page(title="test", body="")

        self.assertIn("--chat-widget-bottom", page_html)
        self.assertIn("--qa-widget-bottom", page_html)
        self.assertIn("calc(100dvh - var(--chat-widget-bottom) - 16px)", page_html)
        self.assertIn("calc(100dvh - var(--qa-widget-bottom) - 16px)", page_html)
        self.assertIn(".chat-widget .chat-log { flex: 1 1 auto; min-height: 0;", page_html)

    def test_theme_toggle_defaults_to_light_and_persists_dark_mode_choice(self):
        controls = web_app.user_session_controls({"name": "민수", "role": "user"})
        page_html = web_app.page(title="test", body=controls)

        self.assertIn('id="theme-toggle"', controls)
        self.assertIn("다크 모드로 전환", controls)
        self.assertIn('class="theme-toggle-thumb"', controls)
        self.assertIn('localStorage.getItem("research-agent-theme")', page_html)
        self.assertIn('localStorage.setItem(storageKey, nextTheme)', page_html)
        self.assertIn('html[data-theme="dark"]', page_html)
        self.assertIn('transform: translateX(32px)', page_html)
        self.assertIn('toggle.setAttribute("aria-pressed", String(dark))', page_html)
        self.assertIn("--accent: #35d5c2", page_html)

    def test_mobile_catalog_header_keeps_session_controls_visible(self):
        page_html = web_app.page(title="test", body="")

        self.assertIn('.catalog-v2-header .user-chip { display: inline-flex;', page_html)
        self.assertIn('.catalog-v2-header .logout-form { display: block;', page_html)
        self.assertNotIn('.catalog-v2-header .user-chip, .catalog-v2-header .logout-form { display: none;', page_html)

    def test_catalog_v1_renderer_is_preserved_for_rollback(self):
        cookie = self.signup_and_login()
        experiments = [{"competition": "demo", "topic": "Demo", "state": "ready"}]
        with patch.dict("os.environ", {"RESEARCH_AGENT_CATALOG_DESIGN": "v1"}), patch.object(
            web_app, "load_experiments", return_value=experiments
        ):
            status, _, html = self.request("GET", "/experiments", cookie=cookie)

        self.assertEqual(200, status)
        self.assertIn('class="back-button" href="/"', html)
        self.assertIn('class="experiment-card-open" href="/?competition=demo"', html)

    def test_user_can_use_multiple_experiments_and_release_one(self):
        cookie = self.signup_and_login()
        experiments = [
            {"competition": "demo", "topic": "Demo", "state": "ready"},
            {"competition": "other", "topic": "Other", "state": "ready"},
        ]
        payload = {
            "snapshot": {"competition": "other", "topic": "Other", "latest": {}, "best": {}},
            "experiments": experiments,
            "pending_requests": [{"request_id": "private", "question": "private"}],
        }

        with patch.object(web_app, "_registered_competition_ids", return_value={"demo", "other"}):
            status, headers, _ = self.request(
                "POST", "/assign-experiment", form={"competition": "demo"}, cookie=cookie
            )
        self.assertEqual(303, status)
        self.assertIn("/experiments", headers["Location"])
        with patch.object(web_app, "_registered_competition_ids", return_value={"demo", "other"}):
            status, _, _ = self.request("POST", "/assign-experiment", form={"competition": "other"}, cookie=cookie)
        self.assertEqual(303, status)

        owned_payload = {
            "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
            "experiments": experiments,
            "pending_requests": [],
        }
        with patch.object(web_app, "app_state", return_value=owned_payload):
            status, _, owned_html = self.request("GET", "/?competition=demo", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn("내 실험", owned_html)
        self.assertIn('data-open-modal="control-modal"', owned_html)
        self.assertIn('id="chat-fab"', owned_html)

        with patch.object(web_app, "app_state", return_value=payload):
            status, _, html = self.request("GET", "/?competition=other", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('data-open-modal="control-modal"', html)
        self.assertIn('id="chat-fab"', html)
        self.assertIn("private", html)

        status, _, _ = self.request("POST", "/unassign-experiment", form={"competition": "other"}, cookie=cookie)
        self.assertEqual(303, status)

        status, _, body = self.request(
            "POST",
            "/api/question",
            form={"competition": "other", "question": "수정해줘"},
            cookie=cookie,
        )
        self.assertEqual(403, status)
        self.assertIn("결과와 산출물만", body)

    def test_admin_access_page_lists_users_and_assignments(self):
        self.signup_and_login()
        _, headers, _ = self.login("운영자", "admin-password")
        admin_cookie = headers["Set-Cookie"].split(";", 1)[0]
        experiments = [{"competition": "demo", "topic": "Demo", "state": "ready"}]

        with patch.object(web_app, "load_experiments", return_value=experiments):
            status, _, html = self.request("GET", "/admin/access", cookie=admin_cookie)

        self.assertEqual(200, status)
        self.assertIn("사용자 및 실험 관리", html)
        self.assertIn("민수", html)
        self.assertIn("demo", html)

    def test_admin_can_reassign_and_regular_user_can_register_experiment(self):
        user_cookie = self.signup_and_login()
        _, headers, _ = self.login("운영자", "admin-password")
        admin_cookie = headers["Set-Cookie"].split(";", 1)[0]
        user = web_app.LocalAuthStore().authenticate("민수", "sample-password")
        experiments = [{"competition": "demo", "topic": "Demo", "state": "ready"}]

        with patch.object(web_app, "load_experiments", return_value=experiments):
            status, _, _ = self.request(
                "POST",
                "/admin/assignment",
                form={"user_id": str(user["user_id"]), "competition": "demo"},
                cookie=admin_cookie,
            )
        self.assertEqual(303, status)
        self.assertEqual("demo", web_app.LocalAuthStore().assignment_for_user(user["user_id"]))

        status, _, payload = self.request(
            "POST",
            "/api/register-experiment",
            form={"competition": "blocked"},
            cookie=user_cookie,
        )
        self.assertEqual(200, status)
        self.assertNotIn("운영자만", payload)

    def test_user_registered_experiment_becomes_their_assignment(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "old")
        settings = {"competition": "new-experiment"}

        with patch.object(web_app, "_settings_for_new_experiment_registration", return_value=(settings, None)), patch.object(
            web_app, "_registered_competition_ids", return_value={"old"}
        ), patch.object(web_app, "create_experiment_from_form", return_value=("등록했습니다.", "new-experiment")):
            message, competition = web_app.register_experiment_for_user({}, user)

        self.assertEqual("new-experiment", competition)
        self.assertIn("현재 사용자", message)
        self.assertEqual(["old", "new-experiment"], [item["competition"] for item in store.assignments_for_user(user["user_id"])])

    def test_user_can_only_delete_their_own_experiment_from_management_page(self):
        cookie = self.signup_and_login()
        store = web_app.LocalAuthStore()
        user = store.authenticate("민수", "sample-password")
        store.assign_experiment(user["user_id"], "mine")

        status, headers, _ = self.request(
            "POST",
            "/manage/delete-experiment",
            form={"competition": "other", "confirm_text": "Other 지우기"},
            cookie=cookie,
        )
        self.assertEqual(303, status)
        self.assertIn("본인이 사용 중인 실험만", unquote_plus(headers["Location"]))

        with patch.object(web_app, "_filesystem_topic", return_value="Mine"), patch.object(
            web_app, "delete_experiment", return_value={"ok": True}
        ):
            status, _, _ = self.request(
                "POST",
                "/manage/delete-experiment",
                form={"competition": "mine", "confirm_text": "Mine 지우기"},
                cookie=cookie,
            )
        self.assertEqual(303, status)
        self.assertIsNone(store.assignment_for_user(user["user_id"]))

    def test_deployed_dashboard_hides_management_controls(self):
        payload = {
            "snapshot": {"competition": "demo", "topic": "Demo", "latest": {}, "best": {}},
            "experiments": [{"competition": "demo", "topic": "Demo"}],
            "pending_requests": [],
        }
        with patch.object(web_app, "aws_deployment_mode", return_value=True):
            html = web_app.render_home(payload, current_user={"user_id": 1, "name": "운영자", "role": "admin"})
        self.assertNotIn("실험 바꾸기", html)
        self.assertNotIn("새 실험 등록", html)
        self.assertNotIn("실험 지우기", html)
        self.assertNotIn("사용자·실험 관리", html)

    def test_regular_user_cannot_open_api_key_settings(self):
        self.assertEqual(303, self.signup()[0])
        _, headers, _ = self.login()
        cookie = headers["Set-Cookie"].split(";", 1)[0]

        status, _, _ = self.request("GET", "/settings", cookie=cookie)

        self.assertEqual(403, status)

    def test_auth_startup_requires_both_admin_values(self):
        with patch.dict(
            "os.environ",
            {
                "RESEARCH_AGENT_AUTH_ENABLED": "1",
                "RESEARCH_AGENT_ADMIN_NAME": "운영자",
                "RESEARCH_AGENT_ADMIN_PASSWORD": "",
            },
            clear=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "운영자 이름과 비밀번호"):
                web_app.initialize_local_auth()

    def test_catalog_tutorial_is_shown_once_then_persisted(self):
        cookie = self.signup_and_login()

        status, _, first_page = self.request("GET", "/experiments", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('id="catalog-tour"', first_page)
        self.assertIn('id="experiment-catalog-grid"', first_page)
        self.assertIn('target: "#theme-toggle"', first_page)
        self.assertIn("라이트 모드와 다크 모드를 전환", first_page)

        status, _, payload = self.request(
            "POST",
            "/api/tutorial/complete",
            form={"tutorial_id": "experiment_catalog_v1"},
            cookie=cookie,
        )
        self.assertEqual(200, status)
        self.assertIn('"completed": true', payload)

        status, _, later_page = self.request("GET", "/experiments", cookie=cookie)
        self.assertEqual(200, status)
        self.assertNotIn('id="catalog-tour"', later_page)

        status, _, replay_page = self.request("GET", "/experiments?tutorial=1", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('id="catalog-tour"', replay_page)
        self.assertIn('class="tutorial-help-link"', replay_page)

    def test_dashboard_tutorial_is_shown_once_then_persisted(self):
        cookie = self.signup_and_login()
        user = web_app.LocalAuthStore().authenticate("민수", "sample-password")
        web_app.LocalAuthStore().assign_experiment(user["user_id"], "demo")
        payload = {
            "snapshot": {"competition": "demo", "topic": "Demo", "state": "ready", "latest": {}, "best": {}},
            "experiments": [{"competition": "demo", "topic": "Demo", "state": "ready"}],
            "pending_requests": [],
        }

        with patch.object(web_app, "app_state", return_value=payload):
            status, _, first_page = self.request("GET", "/?competition=demo", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('id="dashboard-tour"', first_page)
        self.assertIn('id="experiment-summary"', first_page)
        self.assertIn('id="trial-list-panel"', first_page)
        self.assertIn('id="experiment-control-button"', first_page)
        self.assertIn('id="experiment-insight-button"', first_page)
        self.assertIn('target: "#theme-toggle"', first_page)
        self.assertIn("라이트 모드와 다크 모드를 전환", first_page)
        self.assertIn('RAG 문서 기반 답변을 하는 챗봇입니다', first_page)

        tutorial = web_app.experiment_dashboard_tutorial(can_edit=True)
        self.assertIn('#experiment-insight-button', tutorial)
        self.assertNotIn('#experiment-feedback-button', tutorial)

        status, _, payload = self.request(
            "POST",
            "/api/tutorial/complete",
            form={"tutorial_id": "experiment_dashboard_v1"},
            cookie=cookie,
        )
        self.assertEqual(200, status)
        self.assertIn('"completed": true', payload)

        with patch.object(web_app, "app_state", return_value={"snapshot": {"competition": "demo"}, "experiments": [], "pending_requests": []}):
            status, _, later_page = self.request("GET", "/?competition=demo", cookie=cookie)
        self.assertEqual(200, status)
        self.assertNotIn('id="dashboard-tour"', later_page)

        with patch.object(web_app, "app_state", return_value={"snapshot": {"competition": "demo"}, "experiments": [], "pending_requests": []}):
            status, _, replay_page = self.request("GET", "/?competition=demo&tutorial=1", cookie=cookie)
        self.assertEqual(200, status)
        self.assertIn('id="dashboard-tour"', replay_page)
        self.assertIn('class="tutorial-help-link"', replay_page)


if __name__ == "__main__":
    unittest.main()
