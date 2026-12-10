import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from bs4 import BeautifulSoup

from research_agent import bike_pipeline_preview as preview
from research_agent import desktop_app
from research_agent.knowledge_graph_view import FRAME_BRIDGE


class BikePipelinePreviewTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.environment = patch.dict(os.environ, {"RESEARCH_AGENT_DATA_ROOT": str(self.root), "RESEARCH_AGENT_AUTH_ENABLED": "0"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        competition = self.root / "competitions" / preview.COMPETITION
        competition.mkdir(parents=True)
        state = {"current_state": {"best_trial": {"trial_id": "trial_002", "lb_score": .3}}}
        (competition / "state.yaml").write_text(json.dumps(state), encoding="utf-8")
        for trial, score, feature in (("trial_001", .5, "old_feature"), ("trial_002", .4, "new_feature")):
            folder = self.root / "experiments" / preview.COMPETITION / trial
            (folder / "internal").mkdir(parents=True)
            stages = [
                {"id": "feature_representation", "included": True, "actual_applied": [feature], "structured_details": {"final_feature_columns": [feature]}},
                {"id": "training", "included": True, "actual_applied": ["fit"], "structured_details": {}},
                {"id": "evaluation", "included": True, "actual_applied": [str(score)], "structured_details": {"cv_score": score}},
            ]
            (folder / "internal" / "pipeline_structure.json").write_text(json.dumps({"stages": stages, "metric": "rmsle", "objective": "minimize"}), encoding="utf-8")
            metrics = {"cv_score": score}
            if trial == "trial_002":
                metrics.update(base_trial="trial_001", training_procedure={"temporal_sample_weighting": {"enabled": True, "w_min": .6, "w_max": 1.4}})
            (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    def test_entry_point_is_only_inside_personal_bike_detail(self):
        def markup(slug):
            return f'<html><head></head><body><input id="current-competition" value="{slug}"><div id="trial-detail-modal"><div class="modal-head"><h2>회차 상세</h2></div></div></body></html>'
        bike = BeautifulSoup(desktop_app.personal_page(markup(preview.COMPETITION)), "html.parser")
        self.assertIsNotNone(bike.select_one("#trial-detail-modal #bike-pipeline-preview-link"))
        other = desktop_app.personal_page(markup("titanic"))
        self.assertNotIn("bike-pipeline-preview-link", other)
        self.assertNotIn("bike-pipeline-preview-link", markup(preview.COMPETITION))

    def test_best_default_selected_trial_and_recorded_changes(self):
        best = preview.preview_payload(preview.COMPETITION)
        self.assertEqual("trial_002", best["trial"])
        self.assertEqual(.4, best["cv"])
        self.assertEqual(.5, best["base_cv"])
        self.assertEqual(.3, best["lb"])
        self.assertIn("training", best["changed_stages"])
        selected = preview.preview_payload(preview.COMPETITION, "trial_001")
        self.assertEqual("trial_001", selected["trial"])
        self.assertEqual(.5, selected["cv"])
        self.assertIsNone(selected["lb"])
        self.assertEqual([], selected["changed_stages"])

    def test_cross_competition_traversal_and_missing_records(self):
        with self.assertRaises(FileNotFoundError):
            preview.preview_payload("titanic", "trial_001")
        with self.assertRaises(ValueError):
            preview.preview_payload(preview.COMPETITION, "../../private")
        with self.assertRaises(FileNotFoundError):
            preview.preview_payload(preview.COMPETITION, "trial_999")

    def test_graph_contains_applied_concepts_for_selected_trial_only(self):
        knowledge = preview.preview_payload(preview.COMPETITION, "trial_002")["knowledge"]
        nodes = {node["id"]: node for node in knowledge["nodes"]}
        self.assertEqual({"features", "time_weight", "metric"}, set(nodes))
        self.assertEqual([0, 1], nodes["features"]["groups"])
        self.assertEqual(["new_feature"], nodes["features"]["evidence"]["columns"])
        self.assertEqual(.6, nodes["time_weight"]["evidence"]["w_min"])
        self.assertTrue(all(node["source"].startswith("trial_002 / ") for node in nodes.values()))
        self.assertNotIn("old_feature", json.dumps(knowledge))
        previous = preview.preview_payload(preview.COMPETITION, "trial_001")["knowledge"]
        self.assertNotIn("time_weight", {node["id"] for node in previous["nodes"]})

    def test_concept_links_require_recorded_endpoints_and_disabled_methods_are_omitted(self):
        metrics = {"feature_columns": ["hr_sin", "hr_cos"], "target_transform": "log1p",
                   "postprocess": "expm1_then_clip_min_0", "metric": "rmsle",
                   "training_procedure": {"temporal_sample_weighting": {"enabled": False}}}
        knowledge = preview._applied_knowledge({}, metrics, "trial_005")
        nodes = {node["id"]: node for node in knowledge["nodes"]}
        self.assertIn("hour_cycle", nodes)
        self.assertNotIn("month_cycle", nodes)
        self.assertNotIn("time_weight", nodes)
        self.assertNotIn("estimator", nodes)
        self.assertIn({"source": "target_transform", "target": "postprocess", "label": "목표 척도"}, knowledge["edges"])
        self.assertTrue(all(edge["source"] in nodes and edge["target"] in nodes for edge in knowledge["edges"]))
        self.assertEqual({"nodes": [], "edges": []}, preview._applied_knowledge({}, {}, "trial_005"))

    def test_script_payload_cannot_escape_json_element(self):
        folder = self.root / "experiments" / preview.COMPETITION / "trial_002"
        payload = {"stages": [{"id": "preprocessing", "included": True, "actual_applied": ["</script><img src=x onerror=alert(1)>"]}]}
        (folder / "internal" / "pipeline_structure.json").write_text(json.dumps(payload), encoding="utf-8")
        html = preview.render_preview(preview.COMPETITION)
        soup = BeautifulSoup(html, "html.parser")
        data = json.loads(soup.select_one("#preview-data").string)
        self.assertEqual(payload["stages"][0]["actual_applied"], data["groups"][1]["stages"][0]["actual_applied"])
        self.assertIsNone(soup.select_one("img"))

    def test_reference_keeps_untrusted_frame_and_both_security_policies(self):
        source_path = Path(preview.__file__).parent / "assets" / "desktop" / "pipeline_constellation_reference.html"
        original = BeautifulSoup(source_path.read_text(encoding="utf-8"), "html.parser")
        rendered = BeautifulSoup(preview.render_reference(preview.COMPETITION, "trial_002"), "html.parser")
        frame = rendered.select_one("#codex-visualization")
        self.assertEqual(["allow-scripts"], frame["sandbox"])
        layout = (source_path.parent / "pipeline_page_layout.html").read_text(encoding="utf-8")
        self.assertEqual(original.select_one("iframe")["data-srcdoc"], frame["data-srcdoc"].replace(FRAME_BRIDGE + layout, ""))
        self.assertEqual(original.select_one('meta[http-equiv="Content-Security-Policy"]')["content"],
                         rendered.select_one('meta[http-equiv="Content-Security-Policy"]')["content"])
        inner = BeautifulSoup(frame["data-srcdoc"], "html.parser")
        self.assertIn("frame-src 'none'", inner.select_one('meta[http-equiv="Content-Security-Policy"]')["content"])
        self.assertIn("trial_015", rendered.select_one("#reference-toolbar").text)
        self.assertIn("trial=trial_002", rendered.select_one("#reference-toolbar a")["href"])
        self.assertIn("view=records", rendered.select_one("#reference-toolbar a")["href"])
        popup = rendered.select_one("#desktop-knowledge")
        self.assertIsNotNone(popup.select_one("#research-knowledge-mesh"))
        self.assertEqual(6, len(popup.select(".km-filters button")))
        self.assertEqual([], popup.select("script[src]"))

    def test_records_page_also_uses_offline_knowledge_popup(self):
        rendered = BeautifulSoup(preview.render_preview(preview.COMPETITION, "trial_002"), "html.parser")
        self.assertIsNotNone(rendered.select_one("#desktop-knowledge #research-knowledge-mesh"))
        self.assertIsNotNone(rendered.select_one("#parts"))
        self.assertIsNotNone(rendered.select_one("#open-graph"))

    def test_csv_aggregates_are_current_observations_and_keep_zero(self):
        data = self.root / "csv"
        data.mkdir()
        (data / "train.csv").write_text("datetime,count,workingday\n2011-01-01 00:00:00,0,0\n2011-01-03 00:00:00,20,1\n2011-01-03 01:00:00,nan,1\n", encoding="utf-8")
        profile = {"data_dir": str(data)}
        (self.root / "competitions" / preview.COMPETITION / "execution_profile.yaml").write_text(json.dumps(profile), encoding="utf-8")
        result = preview._current_data_profile()
        self.assertEqual(2, result["rows"])
        self.assertEqual(1, result["excluded"])
        self.assertEqual(10, result["hourly"][0])
        self.assertIsNone(result["hourly"][1])
        self.assertEqual([0, 20], result["workingday"])

    def test_preview_route_requires_personal_cookie_and_rejects_other_experiments(self):
        with patch("research_agent.web_app.ResearchAgentHandler._gateway_auth_ok", return_value=True):
            server = desktop_app.create_server()
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def request(path, cookie=None):
            client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            client.request("GET", path, headers={"Cookie": cookie} if cookie else {})
            response = client.getresponse()
            result = response.status, dict(response.getheaders()), response.read()
            client.close()
            return result
        try:
            self.assertEqual(403, request("/_desktop/pipeline-preview")[0])
            _, headers, _ = request("/_desktop/open?token=" + server.access_token)
            cookie = headers["Set-Cookie"].split(";", 1)[0]
            self.assertEqual(200, request("/_desktop/pipeline-preview?competition=bike-sharing-demand&trial=trial_002", cookie)[0])
            self.assertEqual(404, request("/_desktop/pipeline-preview?competition=titanic&trial=trial_002", cookie)[0])
            self.assertEqual(400, request("/_desktop/pipeline-preview?competition=bike-sharing-demand&trial=..%2Fsecret", cookie)[0])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
