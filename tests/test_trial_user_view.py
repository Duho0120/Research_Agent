from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.trial_user_view import write_proposed_plan_preview
from research_agent.trial_user_view_effective import render_effective_pipeline_structure


class PipelineStructureModelLabelFallbackTest(unittest.TestCase):
    """The static scanner in trial_artifacts.py only recognizes sklearn-shaped
    names, so a contract trial running something it has no pattern for (an
    ST-GCN, say) leaves model_definition blank. The document must not show
    "모델 `-`" when execution_core's observation journal (see execution_facts.py)
    already knows what actually ran."""

    def test_falls_back_to_the_executed_trial_facts_model_when_the_scan_found_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            internal = out_dir / "internal"
            internal.mkdir()
            (internal / "pipeline_structure.json").write_text(
                json.dumps({"stages": [{"id": "model_definition", "included": True, "structured_details": {}}]}),
                encoding="utf-8",
            )
            (internal / "executed_trial_facts.json").write_text(
                json.dumps({"model": {"estimator": "SkeletonSTGCN", "source": "execution_observation"}}),
                encoding="utf-8",
            )
            summary = {"trial_id": "trial_001", "metric": "macro_f1", "local_score": 0.9}

            document = render_effective_pipeline_structure(out_dir, summary)

            self.assertIn("SkeletonSTGCN", document)
            self.assertNotIn("| 모델 | `-` |", document)

    def test_a_real_static_match_is_never_overridden_by_the_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            internal = out_dir / "internal"
            internal.mkdir()
            (internal / "pipeline_structure.json").write_text(
                json.dumps({"stages": [{"id": "model_definition", "included": True,
                                        "structured_details": {"estimator": "RandomForestClassifier"}}]}),
                encoding="utf-8",
            )
            (internal / "executed_trial_facts.json").write_text(
                json.dumps({"model": {"estimator": "SkeletonSTGCN", "source": "execution_observation"}}),
                encoding="utf-8",
            )
            summary = {"trial_id": "trial_001", "metric": "macro_f1", "local_score": 0.9}

            document = render_effective_pipeline_structure(out_dir, summary)

            self.assertIn("RandomForestClassifier", document)
            self.assertNotIn("SkeletonSTGCN", document)


class WriteProposedPlanPreviewTest(unittest.TestCase):
    def test_writes_korean_labeled_preview_from_proposed_plan_without_execution_facts(self):
        # Before a trial has been coded/executed, resolve_trial_plan() (used by
        # the post-execution render path) has nothing to resolve. This preview
        # must render directly from the plan the planner just produced, so the
        # dashboard has a Korean-labeled document even before code writing runs.
        plan = {
            "plan_type": "continuation_delta_plan",
            "source_trial_id": "trial_012",
            "primary_change_axis": "feature_engineering:new_simple_numeric_features",
            "plan_title": "Add windspeed_zero indicator on top of trial_012",
            "rationale": "Keep Poisson HGBR fixed; add one low-risk feature.",
            "change_details": ["Name: windspeed_is_zero", "Formula: (windspeed <= 1e-3).astype(int)"],
            "keep_unchanged": ["model_definition: HistGradientBoostingRegressor with current params"],
            "candidate": {"name": "windspeed_is_zero", "description": "flag near-zero windspeed readings"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                preview_path = write_proposed_plan_preview(
                    "demo", "trial_013", plan, metric="rmsle", objective="minimize"
                )
                content = preview_path.read_text(encoding="utf-8")

            self.assertTrue(preview_path.is_file())
            self.assertIn("trial_013 실험 계획", content)
            self.assertIn("기준 trial", content)
            self.assertIn("trial_012", content)
            self.assertIn("windspeed_is_zero", content)
            self.assertIn("rmsle", content)

    def test_preview_is_overwritten_by_effective_render_after_execution(self):
        # The preview lives at the same path (01_plan.ko.md) as the
        # post-execution "effective" document. organize_trial_artifacts writes
        # whatever render_user_view_files returns to that same path, so once
        # the trial actually runs, the preview is naturally replaced with the
        # ground-truth version -- no staleness.
        from research_agent.store import write_text
        from research_agent.trial_user_view import render_user_view_files

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                preview_path = write_proposed_plan_preview(
                    "demo",
                    "trial_013",
                    {"plan_title": "proposed", "primary_change_axis": "feature_engineering"},
                )
                with patch(
                    "research_agent.plan_translation.render_effective_user_plan",
                    return_value="# effective content",
                ):
                    files = render_user_view_files(
                        preview_path.parent.parent, {"competition": "demo", "trial_id": "trial_013"}, []
                    )
                write_text(preview_path, files["01_plan.ko.md"])

            content = preview_path.read_text(encoding="utf-8")
            self.assertEqual("# effective content", content)


if __name__ == "__main__":
    unittest.main()
