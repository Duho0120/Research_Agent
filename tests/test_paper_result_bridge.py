"""Exercise result capture against the real Knowledge APIs with fixture models."""
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research_agent import paper_result_bridge as bridge
from research_agent.execution_plan_snapshot import capture_pending_execution_plan, finalize_execution_plan_snapshot
from research_agent.paper_proposal import _write, proposal_path


class PaperResultBridgeTest(unittest.TestCase):
    def setUp(self):
        knowledge = Path(__file__).resolve().parents[2] / "Research_Agent-Knowledge"
        sys.path.insert(0, str(knowledge / "tests"))
        self.addCleanup(lambda: sys.path.remove(str(knowledge / "tests")))
        try:
            from test_paper_service import setup
            from research_knowledge import paper_service
        except ImportError:
            self.skipTest("Use the Knowledge Python environment and src on PYTHONPATH")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.slug = "text-retrieval"
        source, run, _, _, _, runtime = setup(self.root / "fixture", name=self.slug)
        paper_service.grant_external(source, run["id"], note="Synthetic fixture calls only")
        waiting = paper_service.advance(source, run["id"], runtime)
        self.assertEqual("awaiting_review", waiting["status"], waiting["reason"])
        paper_service.review(source, run["id"], decision="approve", note="Fixture user approval", runtime=runtime)
        done = paper_service.advance(source, run["id"], runtime)
        self.assertEqual("completed", done["status"])
        self.review = self.root / "review"
        shutil.copytree(source.root, self.review / self.slug)
        env = patch.dict(os.environ, {"RESEARCH_AGENT_DATA_ROOT": str(self.root / "app"),
                                     "RESEARCH_AGENT_PAPER_REVIEW_ROOT": str(self.review),
                                     "RESEARCH_AGENT_DESKTOP_PAPER": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.request = done
        self.trial = "trial_005"
        self.trial_dir = self.root / "app" / "experiments" / self.slug / self.trial
        self.trial_dir.mkdir(parents=True)
        self.key = "LP-" + "a" * 24
        self.adoption = {"request_id": done["id"], "proposal_id": self.key,
                         "comparison_sha256": "f" * 64,
                         "evidence": [{"page": item["page"], "evidence_id": item["evidence_id"]}
                                      for item in done["data"]["review_card"]["source_evidence"]]}
        _write(proposal_path(self.slug, self.key), {"id": self.key, "competition": self.slug,
               "selection": "adopt", "planning_trial": self.trial, "request_id": done["id"]})
        _write(self.trial_dir / "demo_experiment_plan.json", {"paper_adoption": self.adoption})
        markdown = "# Plan\n\n- paper_comparison_sha256: " + "f" * 64 + "\n\n## Primary Change Axis\n\nrepresentation\n"
        (self.trial_dir / "next_experiment.md").write_text(markdown, encoding="utf-8")
        capture_pending_execution_plan(self.slug, self.trial, request_text="## Next Experiment\n" + markdown)
        finalize_execution_plan_snapshot(self.slug, self.trial)
        _write(self.trial_dir / "metrics.json", {"metric": "supplied_metric", "objective": "minimize",
                                               "value": 0.0, "split": "fixed-v1"})
        _write(self.trial_dir / "workspace_run.json", {"status": "completed", "execution_id": "first"})

    def deliver(self, failed=False):
        packet = bridge.outcome_packet(self.slug, self.trial, failed=failed)
        _write(self.review / self.slug / "outbox" / (self.trial + ".json"), packet)
        return bridge.import_outcome(self.slug, self.trial)

    def project(self):
        from research_knowledge import paper_service
        from research_knowledge.store import Store
        service = Store(self.review / self.slug)
        return paper_service.project_store(service, self.request)

    def test_completed_result_is_idempotent_retrievable_and_shown_in_graph(self):
        from research_knowledge.round_memory import search_memory
        from research_agent.desktop_knowledge import knowledge_graph
        from research_agent.shared_paper_knowledge import other_experiment_links

        first = self.deliver()
        second = self.deliver()
        self.assertEqual(first["outcome_id"], second["outcome_id"])
        project = self.project()
        outcomes = project.all("experiment_plan_outcome")
        self.assertEqual(1, len(outcomes))
        self.assertEqual({"value": 0.0}, outcomes[0]["metrics"])
        hits = search_memory(project, self.request["project_id"], "text retrieval supplied metric", limit=50)
        self.assertTrue(any(row["source_kind"] == "experiment_plan_outcome" for row in hits))
        graph = knowledge_graph(self.slug, (), root=self.review)
        self.assertTrue(any(row["id"] == first["outcome_id"] for row in graph["nodes"]))
        self.assertTrue(any(edge["target"] == first["outcome_id"] for edge in graph["edges"]))
        self.assertTrue(list((project.root / "vault" / "discussion_outcomes").glob("*.md")))
        links = other_experiment_links(self.review, "other-domain", "text retrieval supplied metric", {"split": "other-split"})
        self.assertTrue(any(row["record_id"] == first["outcome_id"] for row in links))

    def test_normal_result_cycle_delivers_outcome_through_the_local_worker(self):
        from research_agent import simple_yaml
        from research_agent.workspace_result_cycle import process_workspace_result

        simple_yaml.dump({
            "competition": {"name": self.slug, "metric": "supplied_metric", "objective": "minimize"},
            "current_state": {"active_trial": None, "best_trial": None, "consecutive_failures": 0,
                              "submissions_today": 0, "validation_suspected": False},
            "strategy": {"current_focus": "representation", "promising_directions": [], "forbidden_directions": []},
        }, self.root / "app" / "competitions" / self.slug / "state.yaml")
        _write(self.trial_dir / "metrics_collection.json", {
            "status": "collected", "profile_status": "ready", "workspace_run_status": "completed",
        })
        source_root = Path(__file__).resolve().parents[1]
        with patch.dict(os.environ, {"RESEARCH_AGENT_PAPER_APP_SOURCE": str(source_root)}):
            first = process_workspace_result(self.slug, self.trial)
            self.assertEqual("synced", first["paper_knowledge"]["status"], first["paper_knowledge"])
            repeated = process_workspace_result(self.slug, self.trial)
            self.assertEqual("synced", repeated["paper_knowledge"]["status"], repeated["paper_knowledge"])
        self.assertEqual(first["paper_knowledge"]["outcome_id"], repeated["paper_knowledge"]["outcome_id"])
        self.assertEqual(1, len(self.project().all("experiment_plan_outcome")))

    def test_index_failure_can_be_replayed_without_duplicating_the_outcome(self):
        with patch("research_knowledge.round_memory.index_project", side_effect=OSError("Simulated index failure")):
            with self.assertRaises(OSError):
                self.deliver()
        self.assertEqual(1, len(self.project().all("experiment_plan_outcome")))
        self.deliver()
        self.assertEqual(1, len(self.project().all("experiment_plan_outcome")))

    def test_failed_execution_then_new_success_preserves_both(self):
        _write(self.trial_dir / "workspace_run.json", {"status": "failed", "execution_id": "first"})
        failed = self.deliver(failed=True)
        _write(self.trial_dir / "workspace_run.json", {"status": "completed", "execution_id": "repaired"})
        completed = self.deliver()
        self.assertNotEqual(failed["outcome_id"], completed["outcome_id"])
        outcomes = self.project().all("experiment_plan_outcome")
        self.assertEqual({"user_reported_failed", "user_reported_completed"}, {row["status"] for row in outcomes})

    def test_changed_metrics_for_same_execution_are_not_silently_overwritten(self):
        self.deliver()
        _write(self.trial_dir / "metrics.json", {"metric": "supplied_metric", "objective": "minimize", "value": 0.2})
        with self.assertRaisesRegex(ValueError, "different outcome"):
            self.deliver()


if __name__ == "__main__":
    unittest.main()
