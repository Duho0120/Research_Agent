from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.trial_decision import (
    _base_trial_change_axis,
    _planner_constraints,
    write_trial_decision_card,
)


class PlannerConstraintsTest(unittest.TestCase):
    def test_duplicate_submission_excludes_candidate_even_when_local_score_improves(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("research_agent.paths.project_root", return_value=Path(tmp)):
                write_trial_decision_card("demo", "trial_001", metrics={"cv_score": 0.4, "objective": "minimize"})
                card = write_trial_decision_card(
                    "demo", "trial_002",
                    plan={"primary_change_axis": "model_params", "plan_title": "increase regularization"},
                    metrics={"cv_score": 0.39, "objective": "minimize"},
                    submission={"status": "duplicate_submission", "duplicate_of_trial_id": "trial_001"},
                )

        self.assertEqual(0.39, card["local_score"])
        self.assertIsNone(card["lb_score"])
        self.assertIsNone(card["active_axis"])
        self.assertEqual("trial_001", card["duplicate_of_trial_id"])
        self.assertIn("model_params: increase regularization", card["rejected_candidates_by_axis"]["model_params"])
        self.assertTrue(any("can change the predictions" in constraint for constraint in card["planner_constraints"]))

    def test_continue_axis_refinement_states_base_lacks_the_axis_as_a_fact(self):
        # Regression for trial_027: after trial_026's model-family switch to
        # Ridge was not accepted as the new base, trial_027 continued the
        # same axis with recommended_base_trial=trial_014 (still
        # HistGradientBoostingRegressor). The old guidance only said "use
        # trial_014 as the base even if the axis was attempted elsewhere",
        # which the planner read as "Ridge already exists there, just tweak
        # its params" -- producing a patch that looked for Ridge( in code
        # that never had it. This is now a computed FACT (trial_014's own
        # change_axis differs from the active axis), not a hint to infer.
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="model_hyperparameters:Ridge",
            recommended_base_trial="trial_014",
            base_trial_axis="model_params:increase_l2_regularization",
        )
        combined = " ".join(constraints)
        self.assertIn("FACT:", combined)
        self.assertIn("does NOT contain the `model_hyperparameters:Ridge` change yet", combined)
        self.assertIn("trial_014", combined)

    def test_continue_axis_refinement_states_base_already_reflects_the_axis(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="model_hyperparameters:Ridge",
            recommended_base_trial="trial_020",
            base_trial_axis="model_hyperparameters:Ridge",
        )
        combined = " ".join(constraints)
        self.assertIn("FACT:", combined)
        self.assertIn("already reflects this axis", combined)

    def test_continue_axis_refinement_without_known_base_axis_omits_the_fact(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="model_hyperparameters:Ridge",
            recommended_base_trial="trial_014",
        )
        combined = " ".join(constraints)
        self.assertNotIn("FACT:", combined)


class BaseTrialChangeAxisTest(unittest.TestCase):
    def test_looks_up_the_recommended_base_trials_own_axis(self):
        cards = [
            {"trial_id": "trial_013", "change_axis": "feature_selection:x"},
            {"trial_id": "trial_014", "change_axis": "model_params:increase_l2_regularization"},
        ]
        self.assertEqual(
            "model_params:increase_l2_regularization",
            _base_trial_change_axis(cards, "trial_014"),
        )

    def test_returns_none_when_base_trial_not_found(self):
        self.assertEqual(None, _base_trial_change_axis([{"trial_id": "trial_001"}], "trial_099"))

    def test_returns_none_when_no_base_trial_given(self):
        self.assertEqual(None, _base_trial_change_axis([{"trial_id": "trial_001"}], None))


class WriteTrialDecisionCardAxisFactTest(unittest.TestCase):
    def test_continue_axis_refinement_card_builds_on_the_axis_own_best_attempt(self):
        # End-to-end version of the trial_014 -> trial_026 -> trial_027
        # scenario: trial_014 was planned under a different axis, trial_026
        # tried model_hyperparameters:Ridge but did not improve enough to
        # become the global best, so trial_027 continues that axis.
        #
        # Before this fix, recommended_base_trial fell back to the *global*
        # best card (trial_014, still HistGradientBoostingRegressor) purely
        # because trial_026 never got accepted -- forcing trial_027 to
        # re-implement Ridge from scratch instead of tuning the one trial_026
        # already built. axis_local_best_card now prefers trial_026, since
        # it is the strongest non-catastrophic attempt *within this axis*.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_trial_decision_card(
                    "demo",
                    "trial_014",
                    plan={"plan_type": "continuation_delta_plan", "primary_change_axis": "model_params:increase_l2"},
                    metrics={"cv_score": 0.39, "objective": "minimize"},
                )
                # Mild (non-catastrophic) regressions: the axis keeps its
                # refinement attempts. Catastrophic regressions reject
                # immediately and are covered by CatastrophicRegressionTest.
                write_trial_decision_card(
                    "demo",
                    "trial_026",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_014",
                        "primary_change_axis": "model_hyperparameters:Ridge",
                    },
                    metrics={"cv_score": 0.40, "objective": "minimize"},
                )
                card = write_trial_decision_card(
                    "demo",
                    "trial_027",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_026",
                        "primary_change_axis": "model_hyperparameters:Ridge",
                    },
                    metrics={"cv_score": 0.41, "objective": "minimize"},
                )

        self.assertEqual("trial_026", card["recommended_base_trial"])
        combined = " ".join(card["planner_constraints"])
        self.assertIn("FACT:", combined)
        self.assertIn("already reflects this axis", combined)
        # And the score trend across the axis's own attempts is surfaced so
        # the planner can see it regressed twice in a row, not just guess.
        history = [row["trial_id"] for row in card["axis_attempt_history"]]
        self.assertEqual(["trial_026", "trial_027"], history)


class CatastrophicRegressionTest(unittest.TestCase):
    def test_catastrophic_regression_rejects_axis_immediately_without_refinement_attempts(self):
        # Regression for trial_023-025: feature_selection dropped the
        # dominant hour signal and scored 1.248 vs base 0.391 (3.2x worse).
        # The status-only decision treated that like a 0.1% dip and granted
        # the axis two more full trials of "refinement" on an obviously
        # broken idea. A first-attempt regression this large must reject the
        # axis immediately.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_trial_decision_card(
                    "demo",
                    "trial_014",
                    plan={"plan_type": "continuation_delta_plan", "primary_change_axis": "model_params:increase_l2"},
                    metrics={"cv_score": 0.3912, "objective": "minimize"},
                )
                card = write_trial_decision_card(
                    "demo",
                    "trial_023",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_014",
                        "primary_change_axis": "feature_selection:use_only_recommended_numeric_features",
                    },
                    metrics={"cv_score": 1.2483, "objective": "minimize"},
                )

        self.assertTrue(card["catastrophic_regression"])
        self.assertEqual("reject_or_hold", card["decision"])
        self.assertIn("feature_selection:use_only_recommended_numeric_features", card["rejected_axes"])
        self.assertTrue(any("far beyond tuning noise" in item for item in card["planner_constraints"]))

    def test_mild_regression_still_gets_refinement_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_trial_decision_card(
                    "demo",
                    "trial_001",
                    plan={"plan_type": "initial_pipeline_plan"},
                    metrics={"cv_score": 0.3912, "objective": "minimize"},
                )
                card = write_trial_decision_card(
                    "demo",
                    "trial_002",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_001",
                        "primary_change_axis": "feature_engineering:new_feature",
                    },
                    metrics={"cv_score": 0.3950, "objective": "minimize"},
                )

        self.assertFalse(card["catastrophic_regression"])
        self.assertEqual("continue_axis_refinement", card["decision"])


class EstimatorFamilySwapTest(unittest.TestCase):
    def test_rejected_estimator_swap_also_rejects_model_family_axis(self):
        # Regression for trial_026-028: "model_hyperparameters:Ridge" on an
        # HGBR base is a model-family swap wearing a tuning axis's name, and
        # the free-text axis comparison let it bypass the already-rejected
        # model_family axis. When such a trial is rejected, model_family must
        # land in rejected_axes and the planner must be told explicitly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_trial_decision_card(
                    "demo",
                    "trial_014",
                    plan={"plan_type": "continuation_delta_plan", "primary_change_axis": "model_params:increase_l2"},
                    metrics={"cv_score": 0.3912, "objective": "minimize", "model_type": "HistGradientBoostingRegressor"},
                )
                card = write_trial_decision_card(
                    "demo",
                    "trial_026",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_014",
                        "primary_change_axis": "model_hyperparameters:Ridge",
                    },
                    metrics={"cv_score": 0.8628, "objective": "minimize", "model_type": "Ridge"},
                )

        self.assertTrue(card["estimator_family_changed"])
        self.assertIn("model_family", card["rejected_axes"])
        self.assertTrue(any("estimator family" in item for item in card["planner_constraints"]))


class NoChangeSuspectedTest(unittest.TestCase):
    def test_bit_identical_score_to_code_base_is_flagged(self):
        # Regression for trial_008-010: three consecutive trials scored
        # bit-identically to trial_003 because the vague plans changed
        # nothing, yet each burned an axis attempt as if a real experiment
        # had run and failed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("research_agent.paths.project_root", return_value=root):
                write_trial_decision_card(
                    "demo",
                    "trial_003",
                    plan={"plan_type": "continuation_delta_plan", "primary_change_axis": "model_family"},
                    metrics={"cv_score": 0.3540896976524032, "objective": "minimize"},
                )
                card = write_trial_decision_card(
                    "demo",
                    "trial_008",
                    plan={
                        "plan_type": "continuation_delta_plan",
                        "source_trial_id": "trial_003",
                        "primary_change_axis": "sota_architecture_attempt",
                    },
                    metrics={"cv_score": 0.3540896976524032, "objective": "minimize"},
                )

        self.assertTrue(card["no_change_suspected"])
        self.assertTrue(any("bit-identical" in item for item in card["planner_constraints"]))


class AxisNormalizationTest(unittest.TestCase):
    def test_prefix_synonyms_and_spacing_count_as_the_same_axis(self):
        from research_agent.trial_decision import _normalize_axis

        self.assertEqual(
            _normalize_axis("model_params:increase_l2"),
            _normalize_axis("model_hyperparameters: increase_l2"),
        )
        self.assertEqual(
            _normalize_axis("model_hyperparameters: HistGradientBoostingRegressor"),
            _normalize_axis("model_hyperparameters:HistGradientBoostingRegressor"),
        )
        self.assertNotEqual(
            _normalize_axis("model_hyperparameters:Ridge"),
            _normalize_axis("feature_engineering:Ridge"),
        )


class CandidateLabelTest(unittest.TestCase):
    def test_class_names_are_not_truncated_mid_word(self):
        from research_agent.trial_decision import _candidate_label

        # Regression: details were pre-truncated to 90 chars before signal
        # extraction, so long class names near the boundary were stored as
        # fragments ("TransformedTarg") the planner could not match.
        detail = (
            "Wrap the estimator so predictions come back on the original scale using "
            "TransformedTargetRegressor around the existing pipeline model step"
        )
        label = _candidate_label(
            {
                "primary_change_axis": "model_family",
                "plan_title": "Wrap estimator in a target transformer",
                "change_details": [detail],
            }
        )
        self.assertIn("TransformedTargetRegressor", label)
        self.assertNotIn("TransformedTarg |", label)


if __name__ == "__main__":
    unittest.main()


class NoChangeConstraintTest(unittest.TestCase):
    """A bit-identical score has two causes needing opposite responses.

    The single old message asserted the change had not run. That was right for
    trial_013 (a dead module-level constant) and flatly wrong for trial_014,
    whose augmentation genuinely ran over 3,962 of 8,000 training samples --
    sending that planner to re-verify an implementation that was already
    correct, instead of telling it fit()-side changes cannot move this score.
    """

    def _constraints(self, scope, changed=("fit",)):
        from research_agent.trial_decision import _no_change_constraints

        payload = None if scope is None else {"scope": scope, "changed_functions": list(changed)}
        return "\n".join(_no_change_constraints("trial_010", payload))

    def test_fit_only_says_the_change_ran_and_redirects_to_predict(self):
        text = self._constraints("fit_only", changed=("_augment_sequence", "fit"))
        self.assertIn("the change ran", text)
        self.assertIn("_augment_sequence", text)
        self.assertIn("saturated", text)
        self.assertIn("Do NOT plan another change confined to fit()", text)
        self.assertIn("changes what predict() actually computes", text)

    def test_unused_says_the_code_never_executes(self):
        text = self._constraints("unused", changed=())
        self.assertIn("never", text)
        self.assertIn("wire the change into a function that actually runs", text)
        # Must not repeat the fit_only redirect: nothing ran, so there is no
        # evidence yet about whether fit()-side changes are saturated.
        self.assertNotIn("saturated", text)

    def test_predict_path_asks_whether_the_new_path_is_taken(self):
        text = self._constraints("predict_path", changed=("_poly_extrapolation",))
        self.assertIn("did land inside predict()", text)
        self.assertIn("guarded off", text)

    def test_an_unclassifiable_change_keeps_the_original_conservative_warning(self):
        for scope in (None, "unknown"):
            text = self._constraints(scope)
            self.assertIn("verify the change lands in the executed", text)


class AxisLocalBestCardTest(unittest.TestCase):
    """`continue_axis_refinement` should build on the axis's own best
    attempt, not the global best -- see WriteTrialDecisionCardAxisFactTest
    for the end-to-end trial_014/026/027 regression this fixes.
    """

    def test_picks_the_best_non_catastrophic_attempt_within_the_axis(self):
        from research_agent.trial_decision import _axis_local_best_card

        cards = [
            {"trial_id": "trial_002", "source_trial_id": "trial_001", "local_score": 0.40, "catastrophic_regression": False},
            {"trial_id": "trial_003", "source_trial_id": "trial_002", "local_score": 0.42, "catastrophic_regression": False},
        ]
        best = _axis_local_best_card(cards, objective="minimize", best_card_trial_id="trial_001")
        self.assertEqual("trial_002", best["trial_id"])

    def test_excludes_catastrophic_regressions_from_the_axis_pool(self):
        from research_agent.trial_decision import _axis_local_best_card

        cards = [
            {"trial_id": "trial_002", "source_trial_id": "trial_001", "local_score": 0.20, "catastrophic_regression": True},
            {"trial_id": "trial_003", "source_trial_id": "trial_002", "local_score": 0.42, "catastrophic_regression": False},
        ]
        best = _axis_local_best_card(cards, objective="minimize", best_card_trial_id="trial_001")
        self.assertEqual("trial_003", best["trial_id"])

    def test_returns_none_when_every_attempt_is_catastrophic(self):
        from research_agent.trial_decision import _axis_local_best_card

        cards = [{"trial_id": "trial_002", "source_trial_id": "trial_001", "local_score": 0.20, "catastrophic_regression": True}]
        self.assertIsNone(_axis_local_best_card(cards, objective="minimize", best_card_trial_id="trial_001"))

    def test_falls_back_to_global_best_when_the_axis_chain_is_stale(self):
        # The axis's earliest attempt was planned from trial_001, but a
        # different axis was accepted as trial_002 in the meantime -- this
        # axis never built on that acceptance, so its own history cannot be
        # trusted as the next base without silently discarding trial_002.
        from research_agent.trial_decision import _axis_local_best_card

        cards = [{"trial_id": "trial_003", "source_trial_id": "trial_001", "local_score": 0.85, "catastrophic_regression": False}]
        self.assertIsNone(_axis_local_best_card(cards, objective="maximize", best_card_trial_id="trial_002"))

    def test_trusts_the_chain_when_the_earliest_attempt_has_no_recorded_source(self):
        from research_agent.trial_decision import _axis_local_best_card

        cards = [{"trial_id": "trial_002", "source_trial_id": None, "local_score": 0.40, "catastrophic_regression": False}]
        best = _axis_local_best_card(cards, objective="minimize", best_card_trial_id="trial_001")
        self.assertEqual("trial_002", best["trial_id"])

    def test_zero_score_chain_can_continue_after_an_axis_change(self):
        from research_agent.trial_decision import _axis_local_best_card

        history = [
            {"trial_id": "trial_001", "local_score": 0.0},
            {"trial_id": "trial_002", "source_trial_id": "trial_001", "local_score": 0.0},
            {"trial_id": "trial_003", "source_trial_id": "trial_002", "local_score": 0.0},
        ]
        current = {"trial_id": "trial_004", "source_trial_id": "trial_003", "local_score": 0.0}
        best = _axis_local_best_card([current], best_card_trial_id="trial_001", lineage_cards=history)
        self.assertEqual("trial_004", best["trial_id"])

    def test_actual_code_lineage_wins_over_narrative_lineage(self):
        from research_agent.trial_decision import _axis_local_best_card

        history = [{"trial_id": "trial_003", "source_trial_id": "trial_002", "code_base_trial_id": "trial_001"}]
        current = {"trial_id": "trial_004", "source_trial_id": "trial_003", "code_base_trial_id": "trial_003", "local_score": 0.5}
        self.assertIsNone(_axis_local_best_card([current], best_card_trial_id="trial_002", lineage_cards=history))
        self.assertEqual("trial_004", _axis_local_best_card([current], best_card_trial_id="trial_001", lineage_cards=history)["trial_id"])

    def test_missing_or_cyclic_lineage_is_not_treated_as_descendant(self):
        from research_agent.trial_decision import _axis_local_best_card

        current = {"trial_id": "trial_004", "source_trial_id": "trial_003", "local_score": 0.0}
        for history in [[], [
            {"trial_id": "trial_003", "source_trial_id": "trial_002"},
            {"trial_id": "trial_002", "source_trial_id": "trial_003"},
        ]]:
            self.assertIsNone(_axis_local_best_card([current], best_card_trial_id="trial_001", lineage_cards=history))


class AxisSaturationOverrideTest(unittest.TestCase):
    """When the active axis is confined to fit() and just proved it cannot
    move the score, telling the planner both "this can't work" (the
    no_change fit_only FACT) and "keep this axis" (the default
    continue_axis_refinement guidance) in the same card is a direct
    contradiction -- one of them has to win. The saturation finding does.
    """

    def _saturated_scope(self):
        return {"scope": "fit_only", "changed_functions": ["_augment_sequence", "fit"]}

    def test_planner_constraints_override_keep_axis_when_saturated(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="data_augmentation:rigid_2d_jitter",
            recommended_base_trial="trial_014",
            no_change_suspected=True,
            no_change_scope=self._saturated_scope(),
        )
        combined = " ".join(constraints)
        self.assertIn("OVERRIDE:", combined)
        self.assertIn("treat this axis as exhausted", combined.lower())
        self.assertNotIn("Keep the primary improvement axis", combined)
        self.assertNotIn("Do not preserve the failed candidate", combined)

    def test_planner_constraints_keep_axis_when_not_saturated(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="data_augmentation:rigid_2d_jitter",
            recommended_base_trial="trial_014",
            no_change_suspected=False,
            no_change_scope=None,
        )
        combined = " ".join(constraints)
        self.assertNotIn("OVERRIDE:", combined)
        self.assertIn("Keep the primary improvement axis as `data_augmentation:rigid_2d_jitter`", combined)

    def test_planner_constraints_no_override_when_no_change_scope_is_predict_path(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="data_augmentation:rigid_2d_jitter",
            recommended_base_trial="trial_014",
            no_change_suspected=True,
            no_change_scope={"scope": "predict_path", "changed_functions": ["_poly_extrapolation"]},
        )
        combined = " ".join(constraints)
        self.assertNotIn("OVERRIDE:", combined)
        self.assertIn("Keep the primary improvement axis", combined)

    def test_next_guidance_redirects_to_a_different_axis_when_saturated(self):
        from research_agent.trial_decision import _next_guidance

        text = _next_guidance(
            "continue_axis_refinement",
            current_axis="data_augmentation:rigid_2d_jitter",
            recommended_base_trial="trial_014",
            axis_saturated=True,
        )
        self.assertIn("cannot move the score", text)
        self.assertIn("different axis", text)
        self.assertNotIn("apply another candidate", text)


class KeepTechniqueConstraintTest(unittest.TestCase):
    def test_continue_axis_refinement_tells_planner_to_keep_the_technique(self):
        constraints = _planner_constraints(
            "continue_axis_refinement",
            current_axis="model_hyperparameters:Ridge",
            recommended_base_trial="trial_026",
            base_trial_axis="model_hyperparameters:Ridge",
        )
        combined = " ".join(constraints)
        self.assertIn("Keep the same technique", combined)
        self.assertIn("vary", combined)
        self.assertIn("only its parameters", combined)
        self.assertNotIn("Do not preserve the failed candidate", combined)
