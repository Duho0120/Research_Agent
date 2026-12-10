"""Stage 7: model performance/compute, read from real trial records.

Isolated synthetic fixtures. Builds the same internal/execution_observation.json
+ attempt-directory pipeline_summary.json shape execution_core actually
writes, so a bug in how this module reads that shape would show up here.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.trial_compute_view import render_model_compute


def _write_trial(root: Path, experiment: str, trial_id: str, *, pipeline_summary: dict, cv_score=None,
                  status: str = "completed", attempt_name: str = "attempt1") -> None:
    trial = root / "experiments" / experiment / trial_id
    attempt = trial / "internal" / "execution" / attempt_name
    attempt.mkdir(parents=True)
    (trial / "internal" / "execution_observation.json").write_text(
        json.dumps({"attempt_directory": str(attempt), "status": status}), encoding="utf-8",
    )
    (attempt / "pipeline_summary.json").write_text(json.dumps(pipeline_summary), encoding="utf-8")
    if status == "completed":
        metrics = {"trial_id": trial_id}
        if cv_score is not None:
            metrics["cv_score"] = cv_score
        (trial / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


class ModelComputeViewTest(unittest.TestCase):
    def test_no_trials_renders_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("research_agent.paths.project_root", return_value=Path(tmp)):
                self.assertEqual("", render_model_compute("demo"))

    def test_real_measured_values_are_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_trial(root, "demo", "trial_001", pipeline_summary={
                "class_name": "SkeletonSTGCN", "parameter_count": 48213,
                "fit_seconds": 1.234, "inference_seconds": 0.056,
                "peak_memory_bytes": 209715200, "n_inference_samples": 60,
                "python": "C:\\envs\\py\\python.exe", "device": "cpu",
            }, cv_score=0.91)
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_model_compute("demo")

            self.assertIn("SkeletonSTGCN", html)
            self.assertIn("48,213", html)
            self.assertIn("1.234초", html)
            self.assertIn("0.056초", html)
            self.assertIn("200.0 MB", html)
            self.assertIn("0.9100", html)
            self.assertIn("추론 샘플 60개", html)

    def test_unmeasured_values_say_so_and_are_never_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_trial(root, "demo", "trial_001", pipeline_summary={
                "class_name": "PlainEstimator",
                # No parameter_count, peak_memory_bytes: this object had no
                # .parameters() and peak memory could not be read.
                "fit_seconds": 0.5,
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_model_compute("demo")

            self.assertIn("PlainEstimator", html)
            row = html.split("<tbody>")[1].split("</tbody>")[0]
            self.assertEqual(row.count("미측정"), 3)  # params, inference time, memory

    def test_a_trial_that_never_ran_under_the_journal_is_left_out(self):
        """No internal/execution_observation.json at all (a legacy trial, or
        one that predates execution_core's observation journal): it must not
        appear with fabricated blanks -- it is simply not in this table."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "experiments" / "demo" / "trial_001"
            trial.mkdir(parents=True)
            (trial / "metrics.json").write_text(json.dumps({"cv_score": 0.5}), encoding="utf-8")
            with patch("research_agent.paths.project_root", return_value=root):
                self.assertEqual("", render_model_compute("demo"))

    def test_an_older_trial_keeps_its_own_model_after_a_later_trial_runs(self):
        """The same staleness guard as execution_facts.py / execution_progress_view.py:
        each trial's row must come from its own attempt directory, not
        whatever the workspace's shared outputs/ currently holds."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_trial(root, "demo", "trial_001",
                         pipeline_summary={"class_name": "SkeletonSTGCN", "parameter_count": 100})
            _write_trial(root, "demo", "trial_002",
                         pipeline_summary={"class_name": "SkeletonSTGCNv2", "parameter_count": 200})
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_model_compute("demo")

            self.assertIn("trial_001", html)
            self.assertIn("trial_002", html)
            from bs4 import BeautifulSoup
            trial_001_row = str(next(row for row in BeautifulSoup(html,'html.parser').select('tbody tr') if 'trial_001' in row.get_text()))
            self.assertIn("SkeletonSTGCN<", trial_001_row)
            self.assertIn("100", trial_001_row)


    def test_a_failed_retry_does_not_borrow_the_earlier_attempts_score(self):
        """Repro: trial_001 first succeeds with AcceptedModel (cv_score 0.5833,
        written to metrics.json). The same trial_id is then re-run with
        RejectedRetryModel, which gets blocked as a constant predictor --
        execution_observation.json now points at that failed attempt's
        pipeline_summary, but metrics.json is untouched (collect_workspace_metrics
        only writes it when the run completed), so it still holds the old
        score. The row must show RejectedRetryModel as failed, not paired
        with AcceptedModel's score."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_trial(root, "demo", "trial_001",
                         pipeline_summary={"class_name": "AcceptedModel", "parameter_count": 10},
                         cv_score=0.5833333333333333, status="completed", attempt_name="attempt1")
            _write_trial(root, "demo", "trial_001",
                         pipeline_summary={"class_name": "RejectedRetryModel", "parameter_count": 99},
                         status="blocked_constant_predictor", attempt_name="attempt2")
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_model_compute("demo")

            self.assertIn("RejectedRetryModel", html)
            self.assertNotIn("AcceptedModel", html)
            self.assertNotIn("0.5833", html)
            self.assertIn("중단 (상수 예측)", html)


if __name__ == "__main__":
    unittest.main()
