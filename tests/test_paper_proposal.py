import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research_agent import paper_proposal as proposals
from research_agent import simple_yaml


class PaperProposalTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, {
            "RESEARCH_AGENT_DATA_ROOT": str(self.root),
            "RESEARCH_AGENT_PAPER_REVIEW_ROOT": str(self.root / "review"),
            "RESEARCH_AGENT_DESKTOP_PAPER": "1",
        })
        env.start()
        self.addCleanup(env.stop)

    def record(self, competition, axis, target, value, *, validation=False):
        state = self.root / "competitions" / competition / "state.yaml"
        simple_yaml.dump({
            "competition": {"metric": "F1", "objective": "maximize"},
            "current_state": {"active_trial": "trial_004", "validation_suspected": validation},
        }, state)
        metrics = self.root / "experiments" / competition / "trial_004" / "metrics.json"
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text(json.dumps({"metric": "F1", "objective": "maximize", "value": 0.7}), encoding="utf-8")
        decision = {"active_axis": axis, "latest_decision_card": {"trial_id": "trial_004"}}
        context = {"trial_id": "trial_005", "code_base_trial_id": "trial_004", "decision_context": decision}
        need = {"kind": "external_method_evidence", "question": "Which method transfers under this constraint?",
                "reason": "Recorded comparisons cannot separate the methods.", "success_criterion": "Improve F1.",
                "target": {"id": target, "description": target, "value": value},
                "fixed": [{"id": "evaluation", "description": "Fixed split", "value": "held-out"}]}
        return state, decision, context, need

    def test_two_domains_keep_their_own_target_and_deduplicate(self):
        keys = []
        for slug, axis, target, value in (
            ("image-classification", "crop_policy", "crop", {"scale": [0.8, 1]}),
            ("text-retrieval", "reranker_loss", "loss", "pairwise"),
        ):
            _, decision, context, need = self.record(slug, axis, target, value)
            with patch.object(proposals, "load_latest_decision_context", return_value=decision):
                key = proposals.propose(slug, context, need)
                keys.append(key)
                self.assertEqual(key, proposals.propose(slug, context, need))
                self.assertTrue(proposals.pending_proposal(slug, key))
                record = json.loads(proposals.proposal_path(slug, key).read_text(encoding="utf-8"))
                self.assertEqual([target], record["declared"]["axis"]["allowed_targets"])
                self.assertEqual([value, "held-out"], [row["value"] for row in record["declared"]["axis"]["elements"]])
                self.assertIn("기존 지식 확인", proposals.render_proposals(slug, key))
                self.assertNotIn("외부 조사 승인", proposals.render_proposals(slug, key))
        self.assertNotEqual(*keys)

    def test_validation_problem_and_local_gap_do_not_trigger_external_research(self):
        slug = "image-classification"
        _, decision, context, need = self.record(slug, "crop_policy", "crop", 0.8, validation=True)
        with patch.object(proposals, "load_latest_decision_context", return_value=decision):
            self.assertIsNone(proposals.propose(slug, context, need))
        _, decision, context, need = self.record(slug, "crop_policy", "crop", 0.8)
        with patch.object(proposals, "load_latest_decision_context", return_value=decision):
            self.assertIsNone(proposals.propose(slug, context, dict(need, kind="local_comparison")))

    def test_changed_baseline_invalidates_previously_displayed_scope(self):
        slug = "text-retrieval"
        _, decision, context, need = self.record(slug, "reranker_loss", "loss", "pairwise")
        with patch.object(proposals, "load_latest_decision_context", return_value=decision):
            key = proposals.propose(slug, context, need)
            metrics = self.root / "experiments" / slug / "trial_004" / "metrics.json"
            metrics.write_text(json.dumps({"metric": "F1", "objective": "maximize", "value": 0.8}), encoding="utf-8")
            self.assertFalse(proposals.pending_proposal(slug, key))

    def test_real_service_preparation_stops_before_external_provider(self):
        try:
            from research_knowledge.paper_budget import PaperBudget
            from research_knowledge.store import Store
        except ImportError:
            self.skipTest("Run with the separate Knowledge checkout on PYTHONPATH.")
        slug = "text-retrieval"
        _, decision, context, need = self.record(slug, "reranker_loss", "loss", "pairwise")
        ledger = Store(self.root / "ledger")
        with patch.object(proposals, "load_latest_decision_context", return_value=decision), \
                patch("research_knowledge.paper_budget.PaperBudget", side_effect=lambda key: PaperBudget(key, ledger=ledger)), \
                patch("research_knowledge.analysis.OpenAIProvider") as provider:
            key = proposals.propose(slug, context, need)
            proposals.run(slug, key, "prepare")
            provider.assert_not_called()
            record = json.loads(proposals.proposal_path(slug, key).read_text(encoding="utf-8"))
            self.assertEqual("awaiting_external_approval", record["status"])
            self.assertIn("이번에 전달할 실험 정보", proposals.render_proposals(slug, key))
            report = self.root / "review" / slug / "reports" / (record["request_id"] + ".md")
            self.assertIn("호출 없음", report.read_text(encoding="utf-8"))
            from research_knowledge import paper_service

            store = Store(report.parent.parent)
            self.assertIsNone(paper_service.checked(store, record["request_id"])["external_grant"])
            provider.side_effect = ValueError("Missing local credentials")
            proposals.run(slug, key, "investigate")
            request = paper_service.checked(store, record["request_id"])
            self.assertEqual("needs_input", request["status"])
            self.assertEqual(request["spec_sha256"], request["external_grant"]["scope_sha256"])
            provider.assert_called_once()

    def test_adopted_candidate_reaches_normal_next_plan_and_blocks_same_comparison(self):
        from research_agent.execution_plan_snapshot import parse_execution_plan_markdown
        from scripts.generic_workspace_auto_loop import prepare_trial_for_code

        for slug, axis, target, before, after in (
            ("text-retrieval", "reranker_loss", "loss", "pairwise", "listwise"),
            ("image-classification", "crop_policy", "crop", 0.8, 0.9),
        ):
            with self.subTest(competition=slug):
                _, decision, context, need = self.record(slug, axis, target, before)
                directory = self.root / "experiments" / slug
                base = directory / "trial_004" / "internal" / "code_snapshot" / "train.py"
                base.parent.mkdir(parents=True)
                base.write_text("def train():\n    pass\n", encoding="utf-8")
                with patch.object(proposals, "load_latest_decision_context", return_value=decision):
                    key = proposals.propose(slug, context, need)
                    path = proposals.proposal_path(slug, key)
                    record = json.loads(path.read_text(encoding="utf-8"))
                    record.update(status="completed", request_id="PR-test", draft={
                        "paper": {"filename": "test-paper.pdf", "id": "P-test"},
                        "source_evidence": [{"page": 4, "evidence_id": "E-test", "quote": "Fixture"}],
                        "declared_change": {"target_element": target, "before": before, "after": after,
                                            "fixed_element_ids": ["evaluation"]},
                        "plan": {"proposed_change": "Test the paper candidate", "comparison": "Paired evaluation",
                                 "success_rule": "Improve held-out F1", "reject_rule": "Reject if worse"},
                    })
                    proposals._write(path, record)
                    trial = directory / "trial_005"
                    trial.mkdir()
                    (trial / "continuation_context.json").write_text("{}", encoding="utf-8")
                    (trial / "demo_experiment_plan.json").write_text(json.dumps({
                        "status": "ready", "paper_proposal_id": key, "source_trial_id": "trial_004",
                        "change_details": ["Old unrelated change"],
                    }), encoding="utf-8")
                    args = SimpleNamespace(competition=slug)
                    self.assertEqual("awaiting_paper_review", prepare_trial_for_code(args, "trial_005")["status"])
                    proposals.select_candidate(slug, key, "adopt")
                    result = prepare_trial_for_code(args, "trial_005")
                    self.assertEqual("planned", result["status"])
                    plan = result["plan"]
                    self.assertEqual(axis, plan["primary_change_axis"])
                    self.assertEqual(1, len(plan["change_details"]))
                    self.assertEqual(after, plan["paper_adoption"]["after"])
                    self.assertEqual({"evaluation": "held-out"}, plan["paper_adoption"]["fixed"])
                    self.assertEqual("trial_004", plan["code_base_trial_id"])
                    markdown = (trial / "next_experiment.md").read_text(encoding="utf-8")
                    self.assertIn("p.4", markdown)
                    self.assertNotIn("Old unrelated change", markdown)
                    parsed = parse_execution_plan_markdown((trial / "delta_plan.md").read_text(encoding="utf-8"), trial_id="trial_006")
                    self.assertEqual(plan["paper_adoption"]["comparison_sha256"], parsed["paper_adoption"]["comparison_sha256"])
                    prior = directory / "trial_003"
                    (prior / "internal").mkdir(parents=True)
                    (prior / "metrics.json").write_text("{}", encoding="utf-8")
                    (prior / "internal" / "execution_plan_snapshot.json").write_text(json.dumps({"plan": parsed}), encoding="utf-8")
                    blocked = prepare_trial_for_code(args, "trial_005")
                    self.assertEqual("blocked_paper_adoption", blocked["status"])
                    self.assertIn("trial_003", blocked["issues"][0])
                    base.write_text("def train():\n    return 1\n", encoding="utf-8")
                    stale = prepare_trial_for_code(args, "trial_005")
                    self.assertEqual("blocked_paper_adoption", stale["status"])
                    self.assertIn("달라졌습니다", stale["issues"][0])


if __name__ == "__main__":
    unittest.main()
