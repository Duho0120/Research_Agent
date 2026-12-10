import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from research_agent import simple_yaml
from research_agent.submission_policy import automatic_submission_allowed, submission_is_held
from research_agent.container_execution import write_default_container_execution_profile, render_ecs_container_override
from research_agent.agents.submission import submit_trial
from research_agent.cli_app import submit_trial_manually


class SubmissionPolicyTest(unittest.TestCase):
    def test_sdk_upload_is_blocked_before_network_call(self):
        from research_agent.integrations.kaggle_cli import _run_kaggle_command, _KaggleCommandError
        api = Mock()
        with patch('research_agent.submission_policy.submission_is_held', return_value=True):
            with self.assertRaises(_KaggleCommandError):
                _run_kaggle_command(api, ['kaggle', 'competitions', 'submit', '-c', 'demo', '-f', 'file.csv', '-m', 'test'])
        api.competition_submit.assert_not_called()

    def test_selective_prediction_is_saved_per_trial_and_manual_uses_exact_snapshot(self):
        from scripts.generic_workspace_auto_loop import write_loop_trial_result
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / 'workspace'
            workspace.mkdir()
            (workspace / 'submission.csv').write_text('id,y\n1,0.1\n')
            profile = {'platform': 'kaggle', 'kaggle_auto_submit': False, 'project_root': str(workspace),
                       'artifacts': {'submission': ['submission.csv']}}
            with patch('research_agent.paths.project_root', return_value=root):
                simple_yaml.dump(profile, root / 'competitions' / 'demo' / 'execution_profile.yaml')
                write_loop_trial_result({'competition': 'demo', 'trial_id': 'trial_001', 'status': 'completed'})
                snapshot = root / 'experiments' / 'demo' / 'trial_001' / 'submission.csv'
                self.assertEqual(snapshot.read_text(), 'id,y\n1,0.1\n')
                (workspace / 'submission.csv').write_text('id,y\n1,0.9\n')
                with patch('research_agent.cli_app._submit_trial', return_value={'status': 'submitted'}) as submit:
                    result = submit_trial_manually('demo', 'trial_001')
                self.assertTrue(result['ok'])
                self.assertEqual(submit.call_args.kwargs['submission_file'], str(snapshot))
                with patch('research_agent.cli_app._submit_trial') as submit:
                    self.assertEqual(submit_trial_manually('demo', 'trial_002')['status'], 'trial_prediction_missing')
                    submit.assert_not_called()

    def test_legacy_defaults_and_explicit_selective_settings(self):
        self.assertTrue(automatic_submission_allowed('demo',{}))
        self.assertFalse(automatic_submission_allowed('demo',{'kaggle_auto_submit':False}))
        self.assertFalse(automatic_submission_allowed('demo',{'submission_hold':True}))
        self.assertFalse(automatic_submission_allowed('demo',{'platform':'local_research'}))
        self.assertTrue(submission_is_held('demo',{'submission_hold':True}))

    def test_held_competition_cannot_submit_through_agent_or_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('research_agent.paths.project_root',return_value=root):
                simple_yaml.dump({'platform':'kaggle','submission_mode':'kaggle_cli','submission_hold':True},root/'competitions'/'demo'/'execution_profile.yaml')
                runner=Mock()
                result=submit_trial('demo','trial_001','v1','missing.csv',kaggle_competition_slug='demo',kaggle_runner=runner)
                self.assertEqual(result['status'],'submission_on_hold')
                runner.assert_not_called()
                manual=submit_trial_manually('demo','trial_001')
                self.assertEqual(manual['status'],'submission_on_hold')

    def test_selective_container_never_injects_submit_and_resource_overrides_are_honored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('research_agent.paths.project_root',return_value=root):
                write_default_container_execution_profile('demo')
                path=root/'competitions'/'demo'/'container_execution.yaml'
                profile=simple_yaml.load(path)
                profile['submission_mode']='selective'
                profile['resources']={'cpu':4096,'memory':16384}
                simple_yaml.dump(profile,path)
                simple_yaml.dump({'platform':'kaggle','submission_mode':'kaggle_cli'},path.with_name('execution_profile.yaml'))
                result=render_ecs_container_override('demo',user_id=2,trial_count=3)
                self.assertNotIn('--submit',result['containerOverrides'][0]['command'])
                self.assertEqual(result['cpu'],'4096')
                self.assertEqual(result['memory'],'16384')
