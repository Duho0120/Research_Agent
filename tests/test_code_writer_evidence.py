"""Execution evidence must reach the writer, without executing a pipeline."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent import code_writer_evidence as evidence
from research_agent import contract_coding


class ExecutionEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {'RESEARCH_AGENT_DATA_ROOT': str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def write(self, trial, name, value, competition='isolated'):
        path = self.root / 'experiments' / competition / trial / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def record(self, trial, lr, *, status='completed', axis='tuning', extra=None):
        self.write(trial, 'demo_experiment_plan.json', {'primary_change_axis': axis})
        return self.write(trial, 'internal/execution_observation.json', {
            'status': status, 'attempt_id': 'current', 'tasks': [
                {'start_sequence': 1, 'status': 'started', 'observed': {
                    'role': 'training', 'learning_rate': 1}},
                {'start_sequence': 2, 'status': status, 'observed': {
                    'role': 'training', 'epoch': 2, 'learning_rate': lr, **(extra or {})}}]})

    def requirement(self, trial='trial_001', fields=None):
        return {'execution_evidence_requirements': [
            {'kind': 'executed_settings', 'trial_id': trial, 'fields': fields or ['learning_rate']}]}

    def test_actual_training_wins_over_construction_defaults(self):
        self.record('trial_001', .0006)
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement())
        self.assertEqual('ready', pack['status'])
        self.assertEqual(.0006, pack['references']['trial_001']['settings']['learning_rate'])
        self.assertEqual('/tasks/1/observed', pack['references']['trial_001']['sources'][0]['pointer'])

    def test_generic_parameters_and_missing_values_are_not_guessed(self):
        self.record('trial_001', .1, extra={'dropout': .3, 'batch_size': 16})
        self.assertEqual('ready', evidence.build_evidence('isolated', 'trial_002',
            self.requirement(fields=['dropout', 'batch_size']))['status'])
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement(fields=['unknown']))
        self.assertEqual('blocked', pack['status'])
        self.assertNotIn('unknown', pack['references']['trial_001']['settings'])

    def test_failed_execution_cannot_satisfy_completed_requirement(self):
        self.record('trial_001', .1, status='failed')
        self.assertEqual('blocked', evidence.build_evidence('isolated', 'trial_002', self.requirement())['status'])

    def test_failed_training_attempt_is_in_duplicate_history(self):
        self.record('trial_001', .1, status='failed')
        plan = {'execution_evidence_requirements': [
            {'kind': 'attempt_history', 'axis': 'tuning', 'fields': ['learning_rate']}]}
        pack = evidence.build_evidence('isolated', 'trial_002', plan)
        self.assertEqual('ready', pack['status'])
        self.assertEqual(.1, pack['requirements'][0]['attempts'][0]['values']['learning_rate'])

    def test_journal_recovery_excludes_another_attempt(self):
        self.write('trial_001', 'internal/execution_observation.json', {
            'status': 'completed', 'attempt_id': 'current'})
        path = self.root / 'experiments/isolated/trial_001/internal/execution/events.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(json.dumps({
            'attempt_id': attempt, 'task_id': 'train', 'status': 'completed',
            'details': {'role': 'training', 'epoch': 2, 'learning_rate': lr}})
            for attempt, lr in [('current', .02), ('old', .9)]), encoding='utf-8')
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement())
        self.assertEqual(.02, pack['references']['trial_001']['settings']['learning_rate'])
        self.assertTrue(pack['references']['trial_001']['sources'][0]['recovered_from_journal'])

    def test_symbolic_approved_plan_recovers_both_values_and_complete_history(self):
        self.record('trial_001', .1)
        self.record('trial_002', .01)
        plan = {'primary_change_axis': 'tuning', 'candidate':
                'sqrt(executed_lr_trial_001 * executed_lr_trial_002); stop if already attempted'}
        pack = evidence.build_evidence('isolated', 'trial_003', plan)
        self.assertEqual({'executed_lr_trial_001': .1, 'executed_lr_trial_002': .01}, pack['symbol_values'])
        self.assertEqual(2, pack['requirements'][-1]['attempt_count'])

    def test_partial_snapshot_is_recovered_without_reusing_retry_fields(self):
        self.record('trial_001', .02)
        path = self.root / 'experiments/isolated/trial_001/internal/execution/events.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        events = []
        for status, values in [('completed', {'epoch': 2, 'learning_rate': .1, 'dropout': .4}),
                               ('started', {'learning_rate': .02}),
                               ('completed', {'epoch': 2, 'learning_rate': .02, 'batch_size': 16})]:
            events.append({'attempt_id': 'current', 'task_id': 'train', 'status': status,
                           'details': {'role': 'training', **values}})
        path.write_text('\n'.join(map(json.dumps, events)), encoding='utf-8')
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement(fields=['batch_size']))
        settings = pack['references']['trial_001']['settings']
        self.assertEqual('ready', pack['status'])
        self.assertEqual(16, settings['batch_size'])
        self.assertNotIn('dropout', settings)

    def test_other_experiments_future_and_current_records_are_excluded(self):
        self.record('trial_002', .2)
        self.record('trial_003', .3)
        self.write('trial_001', 'internal/execution_observation.json', {'status': 'completed'}, 'other')
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement())
        self.assertEqual('blocked', pack['status'])
        self.assertEqual([], pack['attempt_history'])

    def test_missing_legacy_attempt_settings_block_complete_history(self):
        self.write('trial_001', 'demo_experiment_plan.json', {'primary_change_axis': 'tuning'})
        self.write('trial_001', 'metrics.json', {'cv_score': .5})
        pack = evidence.build_evidence('isolated', 'trial_002', {
            'execution_evidence_requirements': [{'kind': 'attempt_history', 'axis': 'tuning', 'fields': ['learning_rate']}]})
        self.assertEqual('blocked', pack['status'])
        self.assertEqual(['learning_rate'], pack['requirements'][0]['unknown'][0]['fields'])

    def test_invalid_requirement_is_blocked(self):
        for invalid in ['text', [{'kind': 'other', 'fields': ['learning_rate']}],
                        [{'kind': 'executed_settings', 'fields': ['../file']}]]:
            self.assertEqual('blocked', evidence.build_evidence('isolated', 'trial_002', {
                'execution_evidence_requirements': invalid})['status'])

    def test_absent_optional_legacy_evidence_does_not_block_baseline(self):
        self.assertEqual('ready', evidence.build_evidence('isolated', 'trial_001', {})['status'])

    def test_missing_prerequisite_blocks_before_binding_restore_or_api(self):
        self.write('trial_002', 'demo_experiment_plan.json', self.requirement())
        workspace = self.root / 'workspace'
        workspace.mkdir()
        model = workspace / 'model.py'
        model.write_text('original', encoding='utf-8')
        with patch.object(contract_coding, 'load_execution_profile', return_value={'project_root': str(workspace)}), \
             patch('research_agent.personal_input_contract.apply_input_requirements') as bind, \
             patch.object(contract_coding, '_restore_base_code') as restore:
            handoff = contract_coding.build_contract_handoff('isolated', 'trial_002', plan='compare', source_trial_id='trial_001')
        bind.assert_not_called()
        restore.assert_not_called()
        client = Mock()
        result = contract_coding.run_contract_code_writer('isolated', 'trial_002', handoff, client=client, allow_api=True)
        client.create_response.assert_not_called()
        self.assertEqual('execution_evidence', result['blocked_stage'])
        self.assertEqual('original', model.read_text(encoding='utf-8'))

    def test_exact_evidence_reaches_saved_and_actual_request(self):
        self.record('trial_001', .02)
        pack = evidence.build_evidence('isolated', 'trial_002', self.requirement())
        prompt = contract_coding._build_prompt('isolated', plan='compare', primary_axis='tuning',
                    writable=['model.py'], loader_sample=None, feedback=None, execution_evidence=pack)
        handoff = {'prompt': prompt, 'execution_evidence': pack, 'project_root': str(self.root), 'allowed_paths': ['model.py']}
        client = Mock()
        client.create_response.return_value = {'output_text': json.dumps({'status': 'blocked', 'blocking_issues': ['fixture stop']})}
        with patch.object(contract_coding, 'log_decision'), \
             patch('research_agent.agents.code_writer_adapter._record_response_token_usage', return_value={}):
            contract_coding.write_contract_coding_request('isolated', 'trial_002', handoff)
            contract_coding.run_contract_code_writer('isolated', 'trial_002', handoff, client=client)
        folder = self.root / 'experiments/isolated/trial_002'
        self.assertEqual(pack, json.loads((folder / 'internal/code_writer_evidence.json').read_text(encoding='utf-8')))
        sent = client.create_response.call_args.args[0]
        content = sent['input'][1]['content']
        sent_text = content if isinstance(content, str) else ''.join(block['text'] for block in content)
        self.assertEqual(prompt, sent_text)
        self.assertIn(json.dumps(pack, ensure_ascii=False, indent=2), sent_text)
        self.assertEqual(sent, json.loads((folder / 'contract_coding_request.json').read_text(encoding='utf-8')))

    def test_both_planner_prompt_paths_keep_execution_history(self):
        from research_agent.demo_one_cycle import _compact_demo_context_for_prompt, _compact_delta_context_for_prompt
        pack = {'references': {'trial_001': {'settings': {'learning_rate': .02}}}}
        for compact in (_compact_demo_context_for_prompt, _compact_delta_context_for_prompt):
            self.assertEqual(pack, compact({'execution_evidence_history': pack})['execution_evidence_history'])
