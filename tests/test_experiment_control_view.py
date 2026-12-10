import unittest
from unittest.mock import patch

from research_agent.experiment_control_view import render_control_history


class ControlHistoryTest(unittest.TestCase):
    def render(self, rows, record=None):
        with patch("research_agent.experiment_control_view.read_trial_json", return_value=record or {}), \
             patch("research_agent.experiment_control_view.trial_usage_rows", return_value=rows):
            return render_control_history("demo", {"last_completed_trial": "trial_002", "latest": {"trial_id": "trial_003"}})

    def test_groups_by_stage_provider_model_and_uses_recorded_prices(self):
        rows = [{"call_type": "experiment_planning", "model": "gpt-5", "provider": "openai",
                 "input_tokens": 1000, "output_tokens": 100} for _ in range(2)]
        rows.append({"call_type": "plan_translation", "model": "gpt-5.6-luna", "provider": "openai_responses",
                     "input_tokens": 200, "output_tokens": 100})
        html = self.render(rows)
        self.assertIn("trial_002", html)
        self.assertNotIn("trial_003", html)
        self.assertEqual(1, html.count("실험 계획"))
        self.assertIn("계획 번역", html)
        self.assertIn("2,500 토큰", html)
        self.assertIn("$0.00450", html)
        self.assertIn("OpenAI Responses API", html)

    def test_missing_partial_and_unknown_costs_are_not_zero(self):
        self.assertIn("미집계", self.render([]))
        rows = [{"call_type": "code_writing", "model": "<unknown>", "provider": "other", "total_tokens": 5},
                {"call_type": "code_writing", "model": "gpt-5", "provider": "openai", "input_tokens": 1, "output_tokens": 1},
                {"call_type": "result_analysis", "provider": "openai"}]
        html = self.render(rows)
        self.assertIn("&lt;unknown&gt;", html)
        self.assertIn("계산 불가", html)
        self.assertIn("일부 계산", html)
        self.assertIn("일부 집계", html)

    def test_recorded_usage_fallback_and_empty_history(self):
        self.assertIn("모델 미기록", self.render([], {"token_usage": [{"total_tokens": 0}]}))
        with patch("research_agent.experiment_control_view.trial_usage_rows") as read:
            self.assertIn("아직 실행한 회차", render_control_history("demo", {"latest": {"trial_id": "trial_001", "status": "planned"}}))
            read.assert_not_called()

    def test_invalid_trial_does_not_read_files(self):
        with self.assertRaises(ValueError):
            render_control_history("demo", {"last_completed_trial": "../../secret"})
