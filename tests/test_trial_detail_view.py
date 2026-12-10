import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from research_agent import trial_detail_view as view, web_app
from research_agent.state_db import record_token_usage, upsert_trial, upsert_trial_score


class TrialDetailViewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "state.sqlite3"
        for trial, score in [("trial_001", 0.91), ("trial_002", 0.9101)]:
            upsert_trial({"competition_id": "demo", "trial_id": trial, "status": "completed",
                          "source_trial_id": "trial_001" if trial == "trial_002" else None,
                          "plan_summary": "Long English internal plan"}, self.db)
            upsert_trial_score({"competition_id": "demo", "trial_id": trial,
                                "local_score": score, "metric": "roc_auc", "objective": "maximize"}, self.db)

    def render(self, artifacts=None):
        with patch.object(view, "trial_dir", return_value=self.root), \
             patch.object(view, "read_trial_json", side_effect=lambda directory, name: (artifacts or {}).get(name, {})), \
             patch.object(view, "user_insight_trial_records", return_value={}):
            return view.render_trial_detail_popup("demo", "trial_002", self.db)

    def usage(self, trial="trial_002", **values):
        record_token_usage({"competition_id": "demo", "trial_id": trial,
                            "model": "test-model", "call_type": "workspace_code_writing", **values}, self.db)

    def test_tokens_include_retries_and_exclude_other_trials(self):
        self.usage(input_tokens=1000, output_tokens=200, total_tokens=1200)
        self.usage(input_tokens=500, output_tokens=100, total_tokens=600)
        self.usage(trial="trial_001", input_tokens=9999, total_tokens=9999)
        html = self.render()
        self.assertIn("1,800", html)
        self.assertIn("1,500", html)
        self.assertIn("2회", html)
        self.assertIn("코드 작성·수정", html)
        self.assertIn("+0.00010000", html)
        self.assertNotIn("9,999", html)
        self.assertNotIn("Long English internal plan", html)

    def test_missing_and_partial_usage_are_not_zero(self):
        self.assertIn("집계되지 않음", self.render())
        self.usage(input_tokens=10, output_tokens=2)
        self.usage(input_tokens=None, output_tokens=3)
        html = self.render()
        self.assertIn("12 (일부 집계)", html)
        self.assertIn("10 (일부 집계)", html)

    def test_duplicate_submission_and_verified_parameter_change(self):
        html = self.render({
            "submission_run.json": {"status": "duplicate_submission", "duplicate_of_trial_id": "trial_001"},
            "pipeline_delta_applied.json": {"changes": [{"stage_id": "model_definition",
                "before": {"structured_details": {"estimator": "LogisticRegression", "parameters": {"C": 0.5}}},
                "after": {"structured_details": {"estimator": "LogisticRegression", "parameters": {"C": 1.0}}}}]},
            "auto_loop_trial.json": {"code_writer_attempt": 2},
        })
        self.assertIn("중복 제출 생략", html)
        self.assertIn("trial_001와 동일", html)
        self.assertIn("0.5 → 1.0", html)
        self.assertIn("1회", html)

    def test_model_names_are_escaped_and_invalid_paths_rejected(self):
        self.usage(model="<script>alert(1)</script>", total_tokens=0)
        html = self.render()
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)
        with self.assertRaises(ValueError):
            view.render_trial_detail_popup("../demo", "trial_002", self.db)
        with self.assertRaises(FileNotFoundError):
            view.render_trial_detail_popup("demo", "trial_999", self.db)

    def test_insight_is_only_shown_on_its_recorded_target(self):
        record = {"trial_003": {"source_trial_id": "trial_002", "status": "applied", "raw_text": "특성 추가"}}
        with patch.object(view, "trial_dir", return_value=self.root), \
             patch.object(view, "user_insight_trial_records", return_value=record):
            html = view.render_trial_detail_popup("demo", "trial_002", self.db)
        self.assertNotIn("사용자 인사이트", html)

    def test_web_table_opens_popup_without_inline_raw_detail(self):
        row = {"trial_id": "trial_002", "status": "completed"}
        data = {"rows": [row], "user_artifacts_by_trial": {}, "insight_trials": set(),
                "insight_by_trial": {}, "submission_by_trial": {}}
        with patch.object(web_app, "_cached_trial_table_data", return_value=data), \
             patch.object(web_app, "trial_artifact_links", return_value="-"):
            html = web_app.trial_table("demo")
        self.assertEqual(html.count('data-open-trial-detail="trial_002"'), 2)
        self.assertNotIn("<pre>", html)

    def test_stage_table_shows_api_model_and_separate_costs(self):
        rows = [
            {"provider": "openai_responses", "model": "gpt-5", "call_type": "experiment_planning",
             "input_tokens": 1000, "output_tokens": 100, "cached_input_tokens": 200},
            {"provider": "openai_responses", "model": "gpt-5.6-luna", "call_type": "plan_translation",
             "input_tokens": 1000, "output_tokens": 100, "cached_input_tokens": 0, "cache_write_tokens": 0},
        ]
        with patch.object(view, "trial_usage_rows", return_value=rows):
            html = self.render()
        self.assertIn("OpenAI Responses API / gpt-5", html)
        self.assertIn("OpenAI Responses API / gpt-5.6-luna", html)
        self.assertIn("$0.00203", html)
        self.assertIn("$0.00032", html)
        self.assertIn("$0.00235", html)
        self.assertIn("고정 참고값", html)
        self.assertIn("2026-10-06", html)
        self.assertLess(html.index("총 예상 API 비용"), html.index("실험 결과"))

    def test_runtime_nulls_fall_back_to_valid_metrics_and_tabs_are_present(self):
        html = self.render({"trial_detail_metrics.json": {"fit_seconds": None, "duration_seconds": None},
                            "metrics.json": {"fit_seconds": 12.5},
                            "workspace_run.json": {"duration_seconds": 30},
                            "auto_loop_trial.json": {"code_writer": {"code_writer_attempt": 2}}})
        self.assertIn("12.5초", html)
        self.assertIn("30.0초", html)
        self.assertIn("1회", html)
        self.assertIn('role="tablist"', html)
        self.assertIn('data-detail-panel="cost" hidden', html)

    def test_planned_trial_is_labeled_not_executed(self):
        upsert_trial({"competition_id": "demo", "trial_id": "trial_002", "status": "planned"}, self.db)
        html = self.render()
        self.assertIn("실행 전", html)
        self.assertNotIn("원본 산출물에 실행 시간이", html)

    def test_zero_training_time_is_shown_and_mobile_usage_has_no_wide_table(self):
        html = self.render({"metrics.json": {"fit_seconds": 0}})
        self.assertIn("0.0초", html)
        self.usage(input_tokens=100, output_tokens=10, total_tokens=110)
        self.assertIn('class="trial-usage-list"', self.render())

    def test_submitted_trial_shows_rank_population_and_top_percent(self):
        upsert_trial_score({'competition_id':'demo','trial_id':'trial_002','lb_score':0.9,'objective':'maximize'},self.db)
        with patch.object(view,'get_trial_ranking',return_value={'status':'ready','rank':123,'total_teams':1000,
                         'top_percent':'12.3','checked_at':'2026-10-06T00:00:00+00:00'}):
            html=self.render()
        self.assertIn('123위 / 1,000팀',html)
        self.assertIn('상위 12.30%',html)
        self.assertIn('data-trial-ranking',html)
        self.assertIn('동점은 동일 순위',html)


class TrialDetailEndpointTest(unittest.TestCase):
    def test_rank_endpoint_returns_display_fields_and_refreshes_snapshot(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.ResearchAgentHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(web_app,"auth_enabled",return_value=False), \
                 patch.object(web_app.ResearchAgentHandler,"log_message"), \
                 patch.object(web_app,"get_trial_ranking",return_value={'status':'ready','rank':123,'total_teams':1000,'top_percent':'12.3'}) as fetch:
                connection=http.client.HTTPConnection(*server.server_address,timeout=5)
                connection.request('GET','/api/trial-ranking?competition=demo&trial=trial_002')
                response=connection.getresponse()
                payload=json.loads(response.read())
                self.assertEqual(response.status,200)
                self.assertEqual(payload['ranking']['position'],'123위 / 1,000팀')
                self.assertEqual(payload['ranking']['percentile'],'상위 12.30%')
                fetch.assert_called_once_with('demo','trial_002',refresh=True)
                connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_endpoint_returns_popup_content_and_error_states(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.ResearchAgentHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(web_app, "auth_enabled", return_value=False), \
                 patch.object(web_app.ResearchAgentHandler, "log_message"), \
                 patch.object(web_app, "render_trial_detail_popup") as renderer:
                for result, expected in [("<h3>토큰 사용량</h3>", 200), (FileNotFoundError(), 404), (ValueError(), 400)]:
                    renderer.side_effect = result if isinstance(result, Exception) else None
                    renderer.return_value = result
                    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
                    connection.request("GET", "/api/trial-detail?competition=demo&trial=trial_002")
                    response = connection.getresponse()
                    payload = json.loads(response.read())
                    self.assertEqual(response.status, expected)
                    self.assertEqual(payload["ok"], expected == 200)
                    connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
