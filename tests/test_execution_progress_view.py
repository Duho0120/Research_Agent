"""Stage 5: a progress view built from real execution events, not a log tail.

Isolated synthetic fixtures only. Each test runs a real trial through
execution_core (same path contract_execution.py uses) and checks what
execution_progress_view renders from the journal that run actually left
behind -- never from hand-written fixture JSON, so a rendering bug and a
collection bug can't both go unnoticed by matching each other's assumptions.
"""

import json
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

from execution_core import metrics as metrics_module
from research_agent import contract_execution
from research_agent.execution_progress_view import render_execution_progress


LOADER = '''
def load_samples(data_dir, split):
    groups = {"g1": "train", "g2": "train", "g3": "holdout", "g4": "holdout"}
    rows = []
    for group, assignment in groups.items():
        for i in range(5):
            rows.append({"id": f"{group}-{i}", "x": float(i), "label": i % 2,
                         "group": group, "__split": assignment})
    return rows

def label_keys():
    return ["label"]
'''

MODEL = '''
import json, sys

class SkeletonSTGCN:
    pass

def fit(train_samples):
    print(json.dumps({"event": "training_progress", "epoch": 1, "loss": 0.25}), file=sys.stderr, flush=True)
    return SkeletonSTGCN()

def predict_batch(fitted, samples):
    return [{"label": sample["x"] > 2} for sample in samples]
'''

FAILING_MODEL = '''
def fit(train_samples):
    raise RuntimeError("synthetic training failure")

def predict_batch(fitted, samples):
    return []
'''


class ExecutionProgressViewTest(unittest.TestCase):
    def _patched_trial_dir(self, trial_path):
        return mock.patch("research_agent.execution_progress_view.trial_dir", lambda _c, _t: trial_path)

    def test_no_observation_file_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("research_agent.execution_progress_view.trial_dir",
                             lambda _c, _t: Path(tmp) / "trial_001"):
                self.assertIsNone(render_execution_progress("demo", "trial_001"))
        self.assertIsNone(render_execution_progress("demo", None))
        self.assertIsNone(render_execution_progress("", "trial_001"))

    def test_completed_run_shows_real_counts_model_and_score_not_a_guess(self):
        exp_tmp = tempfile.mkdtemp()
        ws_tmp = tempfile.mkdtemp()
        workspace = Path(ws_tmp)
        (workspace / "data_loader.py").write_text(LOADER, encoding="utf-8")
        (workspace / "model.py").write_text(MODEL, encoding="utf-8")
        (workspace / "outputs").mkdir()
        trial_path = Path(exp_tmp) / "trial_001"
        profile = {
            "project_root": str(workspace), "python": sys.executable, "data_dir": str(workspace),
            "artifacts": {}, "execution_model": "contract", "group_key": "group",
            "split_strategy": "predefined", "classification_labels": [0, 1],
            "platform": "local_research",
        }
        spec = metrics_module.resolve("macro_f1")
        with mock.patch.object(contract_execution, "trial_dir", lambda _c, t: trial_path), \
             mock.patch.object(contract_execution, "validate_execution_profile",
                                return_value={"status": "ready", "issues": []}), \
             mock.patch.object(contract_execution, "load_execution_profile", return_value=profile), \
             mock.patch.object(contract_execution, "provision_metric",
                                return_value={"status": "ready", "spec": spec, "confidence": "high"}), \
             mock.patch.object(contract_execution, "log_decision"):
            result = contract_execution.run_contract_pipeline("isolated-demo", "trial_001", run_now=True)
        self.assertEqual("completed", result["status"])

        with self._patched_trial_dir(trial_path):
            html = render_execution_progress("isolated-demo", "trial_001")

        self.assertIsNotNone(html)
        self.assertIn('data-attempt-status="completed"', html)
        self.assertIn("구성 샘플 20", html)  # n_samples counts train_all, before the holdout split
        self.assertIn("SkeletonSTGCN", html)
        self.assertIn("그룹 중복 검사 통과", html)
        self.assertIn("예측 개수 10", html)
        self.assertIn("Macro-F1", html)
        # Test inference never ran for this personal (no-submission) trial --
        # that must read as "건너뜀", not as a silent gap or a failure.
        self.assertNotIn('대회 테스트 데이터 구성', html)
        self.assertNotIn("실행 중 오류", html)  # no failure anywhere in a completed run
        self.assertIn("Epoch", html)
        self.assertNotIn("기술 로그", html)
        self.assertNotIn("execution-progress-technical-log", html)

    def test_a_failure_before_evaluation_does_not_claim_evaluation_happened(self):
        exp_tmp = tempfile.mkdtemp()
        ws_tmp = tempfile.mkdtemp()
        workspace = Path(ws_tmp)
        (workspace / "data_loader.py").write_text(LOADER, encoding="utf-8")
        (workspace / "model.py").write_text(FAILING_MODEL, encoding="utf-8")
        (workspace / "outputs").mkdir()
        trial_path = Path(exp_tmp) / "trial_001"
        profile = {
            "project_root": str(workspace), "python": sys.executable, "data_dir": str(workspace),
            "artifacts": {}, "execution_model": "contract", "group_key": "group",
            "split_strategy": "predefined", "classification_labels": [0, 1],
            "platform": "local_research",
        }
        spec = metrics_module.resolve("macro_f1")
        with mock.patch.object(contract_execution, "trial_dir", lambda _c, t: trial_path), \
             mock.patch.object(contract_execution, "validate_execution_profile",
                                return_value={"status": "ready", "issues": []}), \
             mock.patch.object(contract_execution, "load_execution_profile", return_value=profile), \
             mock.patch.object(contract_execution, "provision_metric",
                                return_value={"status": "ready", "spec": spec, "confidence": "high"}), \
             mock.patch.object(contract_execution, "log_decision"):
            result = contract_execution.run_contract_pipeline("isolated-demo", "trial_001", run_now=True)
        self.assertEqual("failed", result["status"])

        with self._patched_trial_dir(trial_path):
            html = render_execution_progress("isolated-demo", "trial_001")

        self.assertIsNotNone(html)
        self.assertIn('data-attempt-status="failed"', html)
        # Loading and splitting actually completed before fit() blew up.
        self.assertIn('데이터 로더 불러오기 완료', html)
        self.assertIn('학습·검증 분할 적용 완료', html)
        self.assertIn('data-task-status="failed"', html)
        self.assertIn("synthetic training failure", html)
        # Nothing past the failure is shown as completed or as a real score.
        self.assertNotIn('검증 데이터 예측', html)
        self.assertNotIn('검증 지표 평가', html)


class ProgressPanelTrialResolutionTest(unittest.TestCase):
    """web_app.progress_panel() decides which trial's journal to show -- the
    one real-time-refresh correctness depends on: showing the trial that
    just finished, not an empty "next trial" that has not run yet."""

    def test_prefers_current_over_last_completed_over_next(self):
        from research_agent import web_app

        with mock.patch("research_agent.execution_progress_view.render_execution_progress") as rich:
            rich.return_value = "<section>rich</section>"
            web_app.progress_panel({"competition": "demo", "current_trial": "trial_003",
                                     "last_completed_trial": "trial_002", "next_trial": "trial_004"})
            rich.assert_called_once_with("demo", "trial_003")

    def test_falls_back_to_last_completed_when_nothing_is_running(self):
        from research_agent import web_app

        with mock.patch("research_agent.execution_progress_view.render_execution_progress") as rich:
            rich.return_value = "<section>rich</section>"
            web_app.progress_panel({"competition": "demo", "current_trial": None,
                                     "last_completed_trial": "trial_002", "next_trial": "trial_003"})
            rich.assert_called_once_with("demo", "trial_002")

    def test_falls_back_to_the_old_log_panel_when_there_is_no_journal(self):
        from research_agent import web_app

        with mock.patch("research_agent.execution_progress_view.render_execution_progress", return_value=None):
            html = web_app.progress_panel({"competition": "demo", "current_trial": "trial_001", "loop": {}})
        self.assertIn('id="execution-progress"', html)
        self.assertIn("진행 로그", html)


def _run_contract_trial(trial_id, trial_path, workspace, model_source, *, timeout_seconds=None):
    """Runs one trial through contract_execution.run_contract_pipeline, the
    real path the app uses -- not a hand-built execution_observation.json --
    so a fix here is checked against the actual wiring, not a restatement of
    what the code is assumed to do."""
    (workspace / "model.py").write_text(model_source, encoding="utf-8")
    profile = {
        "project_root": str(workspace), "python": sys.executable, "data_dir": str(workspace),
        "artifacts": {}, "execution_model": "contract", "group_key": "group",
        "split_strategy": "predefined", "classification_labels": [0, 1], "platform": "local_research",
    }
    if timeout_seconds is not None:
        profile["timeout_seconds"] = timeout_seconds
    spec = metrics_module.resolve("macro_f1")
    with mock.patch.object(contract_execution, "trial_dir", lambda _c, t: trial_path), \
         mock.patch.object(contract_execution, "validate_execution_profile",
                            return_value={"status": "ready", "issues": []}), \
         mock.patch.object(contract_execution, "load_execution_profile", return_value=profile), \
         mock.patch.object(contract_execution, "provision_metric",
                            return_value={"status": "ready", "spec": spec, "confidence": "high"}), \
         mock.patch.object(contract_execution, "log_decision"):
        return contract_execution.run_contract_pipeline("isolated-demo", trial_id, run_now=True)


FIRST_MODEL = '''
class FirstClassifier:
    pass

def fit(train_samples):
    return FirstClassifier()

def predict_batch(fitted, samples):
    return [{"label": sample["x"] > 2} for sample in samples]
'''

SECOND_MODEL = '''
class SecondClassifier:
    pass

def fit(train_samples):
    return SecondClassifier()

def predict_batch(fitted, samples):
    return [{"label": int(sample["x"]) % 2} for sample in samples]
'''

SLOW_MODEL = '''
import time

class SlowClassifier:
    pass

def fit(train_samples):
    time.sleep(30)
    return SlowClassifier()

def predict_batch(fitted, samples):
    return [{"label": True} for _ in samples]
'''


class CrossTrialIsolationTest(unittest.TestCase):
    """The exact scenario a Codex review of this code found: run trial_001,
    then trial_002 with a different model in the SAME workspace, then
    re-render trial_001 -- its model and score must still be its own, not
    trial_002's (the shared workspace/outputs/ is overwritten by then)."""

    def test_an_older_trials_model_and_score_survive_a_later_trials_run(self):
        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            workspace = Path(ws_tmp)
            (workspace / "data_loader.py").write_text(LOADER, encoding="utf-8")
            (workspace / "outputs").mkdir()
            trial1_path = Path(exp_tmp) / "trial_001"
            trial2_path = Path(exp_tmp) / "trial_002"

            result1 = _run_contract_trial("trial_001", trial1_path, workspace, FIRST_MODEL)
            score1 = result1["trial"]["cv_score"]
            self.assertEqual("completed", result1["status"])

            with mock.patch("research_agent.execution_progress_view.trial_dir",
                             lambda _c, t: {"trial_001": trial1_path, "trial_002": trial2_path}[t]):
                before = render_execution_progress("isolated-demo", "trial_001")
            self.assertIn("FirstClassifier", before)

            result2 = _run_contract_trial("trial_002", trial2_path, workspace, SECOND_MODEL)
            self.assertEqual("completed", result2["status"])
            self.assertNotEqual(score1, result2["trial"]["cv_score"])  # a genuinely different run

            with mock.patch("research_agent.execution_progress_view.trial_dir",
                             lambda _c, t: {"trial_001": trial1_path, "trial_002": trial2_path}[t]):
                after = render_execution_progress("isolated-demo", "trial_001")

            self.assertIn("FirstClassifier", after)
            self.assertNotIn("SecondClassifier", after)
            self.assertIn(f"검증 점수 {score1:.4f}", after)
            self.assertNotIn(f"검증 점수 {result2['trial']['cv_score']:.4f}", after)


class TimeoutStageStatusTest(unittest.TestCase):
    """A terminally failed attempt must never leave a stage reading '실행
    중' (in progress) -- there is nothing running any more by definition."""

    def test_a_timed_out_attempt_never_shows_a_stage_as_running(self):
        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            workspace = Path(ws_tmp)
            (workspace / "data_loader.py").write_text(LOADER, encoding="utf-8")
            (workspace / "outputs").mkdir()
            trial_path = Path(exp_tmp) / "trial_001"

            result = _run_contract_trial("trial_001", trial_path, workspace, SLOW_MODEL, timeout_seconds=2)
            self.assertEqual("failed", result["status"])
            self.assertEqual("timeout", result["trial"]["failed_stage"])

            with mock.patch("research_agent.execution_progress_view.trial_dir", lambda _c, _t: trial_path):
                html = render_execution_progress("isolated-demo", "trial_001")

            self.assertNotIn('data-stage-status="started"', html)
            self.assertIn('data-task-status="failed"', html)
            self.assertIn("시간 초과", html)


class LiveUpdateIncludesRichPanelTest(unittest.TestCase):
    """local_execution_update() is the polling payload the dashboard's JS
    actually consumes. If the rich panel is not in it, the browser never
    sees a trial's stage/epoch/loss change without a full page reload --
    exactly what a Codex review of this code flagged as missing."""

    def test_the_polling_payload_carries_the_rich_panel_markup(self):
        from research_agent import web_app

        with mock.patch("research_agent.execution_progress_view.render_execution_progress") as rich:
            rich.return_value = '<section class="execution-progress-panel">epoch 2</section>'
            snapshot = {
                "competition": "demo", "state": "running", "loop": {"status": "running"},
                "current_trial": "trial_002", "next_trial": None, "last_completed_trial": "trial_001",
                "latest": {}, "best": {}, "pending_request_count": 0,
            }
            payload = web_app.local_execution_update(snapshot, previous_version=web_app.execution_trial_version(snapshot))

        self.assertIn("progress_panel", payload)
        self.assertIn("epoch 2", payload["progress_panel"])
        rich.assert_called_once_with("demo", "trial_002")


if __name__ == "__main__":
    unittest.main()
