import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent import trial_ranking as ranking
from research_agent.state_db import upsert_trial, upsert_trial_score


class TrialRankingTest(unittest.TestCase):
    def test_ranks_ties_zero_and_metric_directions(self):
        result = ranking.score_position('0.90', ['0.95', '0.90', '0.90', '0'], 'maximize')
        self.assertEqual(result['rank'], 2)
        self.assertEqual(result['total_teams'], 4)
        self.assertEqual(result['top_percent'], '50')
        self.assertEqual(result['tied_teams'], 2)
        self.assertEqual(ranking.score_position(0, ['0.95','0'], 'maximize')['rank'], 2)
        self.assertEqual(ranking.score_position(0, ['0','1','2'], 'minimize')['rank'], 1)
        self.assertEqual(ranking.score_position(1, ['0','1','2'], 'minimize')['rank'], 2)

    def test_unknown_scores_do_not_become_zero_percent_or_rank(self):
        for score in [None, True, 'NaN', 'Infinity', 'invalid']:
            self.assertIsNone(ranking.score_position(score, ['1'], 'maximize')['top_percent'])
        self.assertIsNone(ranking.score_position('0.5', ['1'], 'maximize')['rank'])

    def test_full_public_board_required_and_registered_but_unscored_teams_excluded(self):
        data = {'scope':'public','complete':True,'rows':[{'team_id':'1','score':'0'}, {'team_id':'2','score':''}]}
        self.assertEqual(ranking.public_score_distribution(data, 'maximize'), ['0'])
        for changes in [{'scope':'private'}, {'complete':False}, {'rows':[{'team_id':'1','score':'1'}, {'team_id':'1','score':'2'}]}]:
            with self.assertRaises(ValueError):
                ranking.public_score_distribution({**data, **changes}, 'maximize')

    def test_cached_full_board_is_shared_and_rank_metadata_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            db=root/'state.sqlite3'
            for trial, score in [('trial_001',0.9),('trial_002',0)]:
                upsert_trial({'competition_id':'demo','trial_id':trial,'status':'completed'},db)
                upsert_trial_score({'competition_id':'demo','trial_id':trial,'objective':'maximize','lb_score':score},db)
            data={'ok':True,'leaderboard':{'scope':'public','complete':True,'rows':[{'team_id':'a','score':'0.95'},{'team_id':'b','score':'0.9'},{'team_id':'c','score':'0'}]}}
            with patch.object(ranking,'leaderboard_snapshot_path',return_value=root/'memory'/'public_leaderboard_snapshot.json'), \
                 patch.object(ranking,'trial_dir',side_effect=lambda competition, trial: root/trial), \
                 patch.object(ranking,'load_execution_profile',return_value={'platform':'kaggle'}), \
                 patch.object(ranking.kaggle_cli,'fetch_full_leaderboard',return_value=data) as fetch:
                first=ranking.get_trial_ranking('demo','trial_001',refresh=True,db_path=db)
                second=ranking.get_trial_ranking('demo','trial_002',refresh=True,db_path=db)
                fetch.assert_called_once()
                self.assertEqual(first['rank'],2)
                self.assertEqual(second['rank'],3)
                saved=json.loads((root/'trial_001'/'internal'/'leaderboard_rank.json').read_text())
                self.assertEqual(saved['total_teams'],3)
                self.assertTrue(saved['checked_at'])

    def test_failed_refresh_preserves_last_known_rank_with_failure_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'public_leaderboard_snapshot.json').write_text(json.dumps({'scope':'public','slug':'demo',
                'checked_at':'2020-01-01T00:00:00+00:00','scores':['1','0.9']}))
            with patch.object(ranking,'leaderboard_snapshot_path',return_value=root/'public_leaderboard_snapshot.json'), \
                 patch.object(ranking.kaggle_cli,'fetch_full_leaderboard',return_value={'ok':False}):
                data=ranking._snapshot('demo','demo','maximize',True)
            self.assertEqual(data['scores'],['1','0.9'])
            self.assertTrue(data['refresh_failed'])
            self.assertIn('최신 조회 실패',ranking.ranking_display({**ranking.score_position('0.9',data['scores'],'maximize'),**data})['note'])

    def test_duplicate_submission_uses_its_original_score_without_submitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            db=root/'db.sqlite3'
            for trial in ['trial_001','trial_002']:
                upsert_trial({'competition_id':'demo','trial_id':trial},db)
                upsert_trial_score({'competition_id':'demo','trial_id':trial,'objective':'maximize',
                                    'lb_score':0.9 if trial=='trial_001' else None},db)
            with patch.object(ranking,'read_trial_json',return_value={'status':'duplicate_submission','duplicate_of_trial_id':'trial_001'}), \
                 patch.object(ranking,'load_execution_profile',return_value={'platform':'kaggle'}), \
                 patch.object(ranking,'_snapshot',return_value={'scores':['1','0.9'],'checked_at':'2026-10-06T00:00:00+00:00'}):
                result=ranking.get_trial_ranking('demo','trial_002',db_path=db)
            self.assertEqual(result['rank'],2)
            self.assertEqual(result['duplicate_source'],'trial_001')

    def test_no_score_does_not_fetch_and_bad_paths_are_rejected(self):
        with patch.object(ranking,'get_trial_summary',return_value={'lb_score':None}), \
             patch.object(ranking,'read_trial_json',return_value={}), \
             patch.object(ranking.kaggle_cli,'fetch_full_leaderboard') as fetch:
            self.assertEqual(ranking.get_trial_ranking('demo','trial_001',refresh=True)['status'],'score_pending')
            fetch.assert_not_called()
            with self.assertRaises(ValueError):
                ranking.get_trial_ranking('../demo','trial_001')
