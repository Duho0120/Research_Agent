from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.demo_one_cycle import _pin_planning_code_base, _write_continuation_context, build_delta_plan_payload
from research_agent.execution_facts import resolve_trial_plan
from research_agent.execution_plan_snapshot import capture_pending_execution_plan, finalize_execution_plan_snapshot
from research_agent.trial_base import code_base_contract, load_code_base_contract, select_code_base, validate_code_base


class TrialBaseTest(unittest.TestCase):
    def _snapshot(self, root, trial, code):
        path = root / 'experiments' / 'demo' / trial / 'internal' / 'code_snapshot' / 'model.py'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding='utf-8')
        return path

    def test_pin_uses_recommended_base_summary_and_survives_changed_decision(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            root = Path(tmp)
            self._snapshot(root, 'trial_004', 'def fit(rows): return 4\n')
            context = {'source_trial_id': 'trial_007', 'decision_context': {'recommended_base_trial': 'trial_004'}}
            _pin_planning_code_base('demo', 'trial_008', context)
            self.assertEqual('trial_007', context['source_trial_id'])
            self.assertEqual('trial_004', context['base_summary']['base_trial_id'])
            self.assertEqual('trial_004', context['code_base_trial_id'])
            with patch('research_agent.demo_one_cycle.load_latest_decision_context', return_value={'recommended_base_trial': 'trial_001'}):
                _write_continuation_context('demo', 'trial_008', source_trial_id='trial_007')
            saved = json.loads((root / 'experiments/demo/trial_008/continuation_context.json').read_text())
            self.assertEqual('trial_004', select_code_base(saved, saved))
            self.assertEqual('trial_004', saved['recommended_base_trial'])
            self.assertEqual('trial_004', resolve_trial_plan('demo', 'trial_008')['code_base_trial_id'])
            self.assertEqual([], validate_code_base('demo', 'trial_008', saved))

    def test_snapshot_change_or_removal_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            path = self._snapshot(Path(tmp), 'trial_004', 'def fit(rows): return 4\n')
            frozen = code_base_contract('demo', 'trial_004')
            path.write_text('def fit(rows): return 1\n', encoding='utf-8')
            self.assertEqual(['planned_code_base_changed:model.py'], validate_code_base('demo', 'trial_005', frozen))
            path.unlink()
            self.assertEqual(['planned_code_base_changed:model.py'], validate_code_base('demo', 'trial_005', frozen))

    def test_pinned_baseline_does_not_adopt_a_later_recommendation(self):
        self.assertIsNone(select_code_base({'code_base_trial_id': None}, {'recommended_base_trial': 'trial_004'}))

    def test_legacy_plan_keeps_recommended_base_fallback(self):
        self.assertEqual('trial_004', select_code_base({'source_trial_id': 'trial_007'}, {'recommended_base_trial': 'trial_004'}))

    def test_self_reference_is_blocked(self):
        self.assertEqual(['code_base_is_current_trial'], validate_code_base('demo', 'trial_005', {'code_base_trial_id': 'trial_005'}))

    def test_missing_snapshot_and_corrupt_contract_are_blocked(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            frozen = code_base_contract('demo', 'trial_004')
            self.assertEqual(['planned_code_base_missing_snapshot'], validate_code_base('demo', 'trial_005', frozen))
            path = Path(tmp) / 'experiments/demo/trial_005/internal/planned_code_base.json'
            path.parent.mkdir(parents=True)
            path.write_text('{invalid', encoding='utf-8')
            contract = load_code_base_contract('demo', 'trial_005')
            self.assertEqual(['invalid_planned_code_base'], validate_code_base('demo', 'trial_005', contract))

    def test_insight_base_selection_does_not_copy_insight_into_base_contract(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            context = {'source_trial_id': 'trial_002', 'user_insight_override': {'insight_id': 'one-trial'},
                       'decision_context': {'recommended_base_trial': 'trial_001'}}
            _pin_planning_code_base('demo', 'trial_003', context)
            contract = load_code_base_contract('demo', 'trial_003')
            self.assertEqual('trial_001', contract['code_base_trial_id'])
            self.assertNotIn('user_insight_override', contract)
            self.assertEqual({}, load_code_base_contract('demo', 'trial_004'))

    def test_resume_keeps_frozen_base_and_explicit_replan_can_replace_it(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            first = {'source_trial_id': 'trial_004', 'decision_context': {'recommended_base_trial': 'trial_003'}}
            _pin_planning_code_base('demo', 'trial_005', first)
            fresh = {'source_trial_id': 'trial_004', 'decision_context': {'recommended_base_trial': 'trial_001'}}
            _pin_planning_code_base('demo', 'trial_005', fresh)
            self.assertEqual('trial_003', fresh['code_base_trial_id'])
            self.assertEqual('trial_003', fresh['decision_context']['recommended_base_trial'])
            fresh['decision_context']['recommended_base_trial'] = 'trial_001'
            _pin_planning_code_base('demo', 'trial_005', fresh, force=True)
            self.assertEqual('trial_001', fresh['code_base_trial_id'])

    def test_delta_prompt_names_actual_base_and_preserves_narrative_source(self):
        context = {'source_trial_id':'trial_007', 'code_base_trial_id':'trial_004',
                   'base_summary':{'base_trial_id':'trial_004', 'scores':{'local':0.0}, 'plan':{'change_axis':'features:summary'}}}
        payload = build_delta_plan_payload(context, model='test-model')
        prompt = payload['input'][1]['content']
        self.assertIn('"code_base_trial_id": "trial_004"', prompt)
        self.assertIn('"source_trial_id": "trial_007"', prompt)
        self.assertIn('"local_score": 0.0', prompt)

    def test_resolver_keeps_detailed_plan_when_narrative_source_differs_from_base(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            root = Path(tmp)
            self._snapshot(root, 'trial_004', 'def fit(rows): return 4\n')
            context={'source_trial_id':'trial_007', 'decision_context':{'recommended_base_trial':'trial_004'}}
            _pin_planning_code_base('demo','trial_008',context)
            folder=root/'experiments/demo/trial_008'
            (folder/'demo_experiment_plan.json').write_text(json.dumps({
                'trial_id':'trial_008','source_trial_id':'trial_007','primary_change_axis':'training:solver',
                'change_details':['Keep 96 features']}),encoding='utf-8')
            (folder/'workspace_coding_handoff.json').write_text(json.dumps({
                'source_trial_id':'trial_007','code_base_trial_id':'trial_004','recommended_base_trial':'trial_004'}),encoding='utf-8')
            plan=resolve_trial_plan('demo','trial_008')
            self.assertEqual(['Keep 96 features'],plan['change_details'])
            self.assertEqual('trial_004',plan['code_base_trial_id'])

    def test_finalized_execution_keeps_its_original_base_after_new_proposal(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            root = Path(tmp)
            self._snapshot(root, 'trial_003', 'def fit(rows): return 3\n')
            self._snapshot(root, 'trial_001', 'def fit(rows): return 1\n')
            context = {'source_trial_id': 'trial_004', 'decision_context': {'recommended_base_trial': 'trial_003'}}
            _pin_planning_code_base('demo', 'trial_005', context)
            plan_text = '# Plan\n- source_trial_id: trial_004\n\n## Primary Change Axis\n\ntraining:stable_solver\n'
            request = '## Next Experiment\n' + plan_text
            path = root / 'experiments/demo/trial_005/next_experiment.md'
            path.write_text(plan_text, encoding='utf-8')
            capture_pending_execution_plan('demo', 'trial_005', request_text=request)
            finalize_execution_plan_snapshot('demo', 'trial_005')
            context['decision_context']['recommended_base_trial'] = 'trial_001'
            _pin_planning_code_base('demo', 'trial_005', context, force=True)
            plan = resolve_trial_plan('demo', 'trial_005')
            self.assertEqual('trial_003', plan['code_base_trial_id'])

    def test_zero_score_decision_chain_retains_latest_attempt_across_axes(self):
        from research_agent.trial_decision import write_trial_decision_card

        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root', return_value=Path(tmp)):
            write_trial_decision_card('demo', 'trial_001', plan={'code_base_trial_id': None}, metrics={'cv_score': 0.0})
            for number, axis in [(2, 'feature_representation:summary'), (3, 'feature_representation:summary'), (4, 'loss_objective:weighted')]:
                parent = f'trial_{number-1:03d}'
                card = write_trial_decision_card('demo', f'trial_{number:03d}',
                    plan={'source_trial_id': parent, 'code_base_trial_id': parent, 'primary_change_axis': axis},
                    metrics={'cv_score': 0.0})
            self.assertEqual('continue_axis_refinement', card['decision'])
            self.assertEqual('trial_004', card['recommended_base_trial'])
            self.assertEqual('trial_003', card['code_base_trial_id'])
