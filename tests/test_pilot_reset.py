import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from research_agent import simple_yaml
from research_agent.agents.submission import _find_duplicate_submission
from research_agent.state_db import initialize_state_db
from scripts.reset_pilot_experiments import TARGETS, reset_pilot, safe_path


class PilotResetTest(unittest.TestCase):
    def _fixture(self, root):
        with closing(sqlite3.connect(root/'auth.sqlite3')) as db, db:
            db.executescript('CREATE TABLE auth_users(user_id INTEGER,name TEXT); CREATE TABLE experiment_assignments(user_id INTEGER,competition TEXT); CREATE TABLE execution_start_requests(request_id TEXT); CREATE TABLE auth_sessions(user_id INTEGER);')
            db.execute('INSERT INTO auth_users VALUES(2, ?)', ('\ud14c\uc2a4\ud2b8',))
            db.execute('INSERT INTO experiment_assignments VALUES(2, ?)', (TARGETS[0],))
            db.execute('INSERT INTO auth_sessions VALUES(2)')
        initialize_state_db(root/'memory/research_agent.sqlite3')
        for slug in TARGETS+['titanic']:
            folder=root/'competitions'/slug
            folder.mkdir(parents=True)
            workspace=root/'demo_workspaces'/slug
            (workspace/'data').mkdir(parents=True)
            (workspace/'data/train.csv').write_bytes(b'offical-data')
            (workspace/'data_loader.py').write_text('locked loader')
            (workspace/'model.py').write_text('old model')
            simple_yaml.dump({'project_root':str(workspace),'platform':'kaggle','metric':'roc_auc','objective':'maximize','submission_hold':True,'kaggle_auto_submit':False},folder/'execution_profile.yaml')
            simple_yaml.dump({'submission_mode':'selective'},folder/'container_execution.yaml')
            simple_yaml.dump({'competition':{'name':slug},'current_state':{'best_trial':{'cv_score':0.9}}},folder/'state.yaml')
            (root/'experiments'/slug/'trial_001').mkdir(parents=True)
            (root/'memory'/slug).mkdir(parents=True)
            (root/'memory'/slug/'rules.md').write_text('Never upload or call Kaggle submission APIs.')
        ledger=root/'submissions'/TARGETS[0]/'submission_log.jsonl'
        ledger.parent.mkdir(parents=True)
        import hashlib
        ledger.write_text(json.dumps({'trial_id':'trial_001','submission_id':'previous','submission_file_sha256':hashlib.sha256(b'same-prediction').hexdigest()}))

    def test_archives_history_preserves_data_unassigns_and_enables_automatic_submission(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root',return_value=Path(tmp)), patch('scripts.reset_pilot_experiments.project_root',return_value=Path(tmp)):
            root=Path(tmp)
            self._fixture(root)
            dry=reset_pilot()
            self.assertFalse(dry['apply'])
            self.assertTrue((root/'competitions/titanic').exists())
            result=reset_pilot(apply=True)
            backup=Path(result['backup'])
            self.assertTrue((backup/'competitions/titanic').exists())
            self.assertFalse((root/'competitions/titanic').exists())
            for slug in TARGETS:
                workspace=root/'demo_workspaces'/slug
                self.assertEqual(b'offical-data',(workspace/'data/train.csv').read_bytes())
                self.assertTrue((workspace/'data_loader.py').exists())
                self.assertFalse((workspace/'model.py').exists())
                self.assertFalse((root/'experiments'/slug).exists())
                profile=simple_yaml.load(root/'competitions'/slug/'execution_profile.yaml')
                self.assertTrue(profile['kaggle_auto_submit'])
                self.assertFalse(profile['submission_hold'])
                self.assertIsNone(simple_yaml.load(root/'competitions'/slug/'state.yaml')['current_state']['best_trial'])
            with closing(sqlite3.connect(root/'auth.sqlite3')) as db:
                self.assertEqual(0,db.execute('SELECT count(*) FROM experiment_assignments').fetchone()[0])
                self.assertEqual(0,db.execute('SELECT count(*) FROM auth_sessions').fetchone()[0])
            submission=root/'next.csv'
            submission.write_bytes(b'same-prediction')
            duplicate=_find_duplicate_submission(TARGETS[0],submission)
            self.assertEqual('archived/trial_001',duplicate['trial_id'])
            self.assertFalse((root/'submissions'/TARGETS[0]/'submission_log.jsonl').exists())

    def test_unexpected_registration_and_outside_paths_are_blocked(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root',return_value=Path(tmp)), patch('scripts.reset_pilot_experiments.project_root',return_value=Path(tmp)):
            root=Path(tmp)
            self._fixture(root)
            other=root/'competitions/unapproved'
            other.mkdir()
            (other/'execution_profile.yaml').write_text('platform: kaggle')
            with self.assertRaises(ValueError):
                reset_pilot(apply=True)
            self.assertTrue((root/'competitions/titanic').exists())
            with self.assertRaises(ValueError):
                safe_path(root,root.parent)

    def test_metric_settings_can_come_from_legacy_state(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_agent.paths.project_root',return_value=Path(tmp)), patch('scripts.reset_pilot_experiments.project_root',return_value=Path(tmp)):
            root=Path(tmp)
            self._fixture(root)
            slug='playground-series-s6e8'
            folder=root/'competitions'/slug
            profile=simple_yaml.load(folder/'execution_profile.yaml')
            profile.pop('metric')
            profile.pop('objective')
            simple_yaml.dump(profile,folder/'execution_profile.yaml')
            simple_yaml.dump({'competition':{'name':slug,'metric':'roc_auc','objective':'maximize'}},folder/'state.yaml')
            reset_pilot(apply=True)
            state=simple_yaml.load(folder/'state.yaml')
            self.assertEqual('roc_auc',state['competition']['metric'])
            self.assertEqual('maximize',state['competition']['objective'])
