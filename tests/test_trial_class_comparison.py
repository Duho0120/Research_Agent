"""Stage 6: class-level comparison built from real trial records.

Isolated synthetic fixtures. Each test runs against real metrics.json /
execution_profile.yaml files it writes itself, not hand-wired mocks of
trial_class_comparison's internals, so a bug in how it reads those files
would actually show up here.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.trial_class_comparison import render_class_comparison


def _write_profile(root: Path, competition: str, *, class_label_names=None) -> None:
    profile = {
        "schema_version": "1.0", "competition": competition, "platform": "local_research",
        "project_root": str(root / "workspace"), "python": "python", "data_dir": "data",
        "artifacts": {}, "execution_model": "contract",
    }
    if class_label_names is not None:
        profile["class_label_names"] = class_label_names
    path = root / "competitions" / competition / "execution_profile.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")


def _write_trial_metrics(root: Path, competition: str, trial_id: str, metrics: dict) -> None:
    metrics = dict(metrics)
    metrics.setdefault('metric', 'macro_f1')
    trial = root / "experiments" / competition / trial_id
    trial.mkdir(parents=True, exist_ok=True)
    (trial / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")


def _report(f1_by_class: dict[str, float]) -> dict:
    classes = {
        label: {"precision": value, "recall": value, "f1": value, "support": 10}
        for label, value in f1_by_class.items()
    }
    labels = [int(label) for label in f1_by_class]
    return {
        "classes": classes, "labels": labels,
        "confusion_matrix": [[10 if i == j else 0 for j in labels] for i in labels],
        "macro_f1": sum(f1_by_class.values()) / len(f1_by_class),
    }


class ClassComparisonTest(unittest.TestCase):
    def test_no_completed_trials_renders_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo")
            with patch("research_agent.paths.project_root", return_value=root):
                self.assertEqual("", render_class_comparison("demo"))

    def test_second_trial_compares_against_the_first_with_real_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo")
            _write_trial_metrics(root, "demo", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.80, "objective": "maximize",
                "personal_comparison_id": "cond-a",
                "classification_report": _report({"0": 0.70, "1": 0.90}),
            })
            _write_trial_metrics(root, "demo", "trial_002", {
                "trial_id": "trial_002", "cv_score": 0.85, "objective": "maximize",
                "personal_comparison_id": "cond-a",
                "classification_report": _report({"0": 0.75, "1": 0.95}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo")

            self.assertIn("기준 회차: <strong>trial_001</strong>", html)
            self.assertIn("+0.0500", html)  # 0.75 - 0.70 for class 0
            self.assertIn('data-compare-trial="trial_002"', html)
            # trial_002 is the latest, so its block must be the visible one.
            self.assertNotIn('data-compare-trial="trial_002" hidden', html)
            self.assertIn('data-compare-trial="trial_001" hidden', html)

    def test_different_evaluation_condition_is_never_used_as_a_baseline(self):
        """The same guard unit 1 built for auto-improvement judgments
        (comparison_id) must also gate this comparison -- a trial run under a
        different metric/data/split is not a baseline, it's noise."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo")
            _write_trial_metrics(root, "demo", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.99, "objective": "maximize",
                "personal_comparison_id": "cond-a",
                "classification_report": _report({"0": 0.99}),
            })
            _write_trial_metrics(root, "demo", "trial_002", {
                "trial_id": "trial_002", "cv_score": 0.60, "objective": "maximize",
                "personal_comparison_id": "cond-b",  # data/split changed
                "classification_report": _report({"0": 0.60}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo")

            self.assertIn("같은 평가 조건", html)
            self.assertNotIn("기준 회차: <strong>trial_001</strong>", html)
            # No fabricated delta against an incomparable trial.
            self.assertNotIn("+0.3900", html)

    def test_class_names_come_from_the_experiments_own_profile_not_a_constant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo-other", class_label_names={"0": "맑음", "1": "흐림"})
            _write_trial_metrics(root, "demo-other", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.8, "objective": "maximize",
                "classification_report": _report({"0": 0.8, "1": 0.7}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo-other")

            self.assertIn("클래스 0", html)
            self.assertIn("클래스 1", html)
            self.assertNotIn("정상", html)
            self.assertNotIn("병상 이탈", html)

    def test_without_configured_names_shows_the_raw_label_not_a_patient_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo-unnamed")
            _write_trial_metrics(root, "demo-unnamed", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.8, "objective": "maximize",
                "classification_report": _report({"0": 0.8, "1": 0.7}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo-unnamed")

            self.assertIn("클래스 0", html)
            self.assertNotIn("정상", html)
            self.assertNotIn("병상 이탈", html)

    def test_a_trials_recorded_class_names_survive_a_later_profile_edit(self):
        """Repro: trial_001 ran and was recorded under old-normal/old-exit.
        The current profile's class_label_names is later changed to
        new-fall/new-wander. trial_001's own display must still show the
        names that were true when it ran, not the edited ones."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo", class_label_names={"0": "new-fall", "1": "new-wander"})
            _write_trial_metrics(root, "demo", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.8, "objective": "maximize",
                "classification_report": _report({"0": 0.8, "1": 0.7}),
                "class_label_names": {"0": "old-normal", "1": "old-exit"},
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo")

            self.assertIn("old-normal", html)
            self.assertIn("old-exit", html)
            self.assertNotIn("new-fall", html)
            self.assertNotIn("new-wander", html)
            self.assertNotIn("현재 설정 기준으로 표시합니다", html)

    def test_a_trial_without_a_recorded_snapshot_discloses_the_fallback(self):
        """A trial that completed before this snapshot existed has no
        class_label_names of its own -- it may still show the live
        profile's names (better than nothing), but must say so rather than
        silently presenting them as that trial's own verified record."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo", class_label_names={"0": "정상", "1": "병상 이탈"})
            _write_trial_metrics(root, "demo", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.8, "objective": "maximize",
                "classification_report": _report({"0": 0.8, "1": 0.7}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo")

            self.assertIn("클래스 0", html)
            self.assertIn("클래스 이름 미기록", html)

    def test_confusion_matrix_uses_the_same_class_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_profile(root, "demo", class_label_names={"0": "정상", "1": "병상 이탈"})
            _write_trial_metrics(root, "demo", "trial_001", {
                "trial_id": "trial_001", "cv_score": 0.8, "objective": "maximize",
                "classification_report": _report({"0": 0.8, "1": 0.7}),
            })
            with patch("research_agent.paths.project_root", return_value=root):
                html = render_class_comparison("demo")

            self.assertIn("혼동행렬", html)
            self.assertIn("행: 실제 클래스", html)
            self.assertIn("클래스 0", html)
            self.assertIn("클래스 1", html)


if __name__ == "__main__":
    unittest.main()
