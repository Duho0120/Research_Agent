import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent import simple_yaml, web_app
from research_agent.competition_links import competition_page_url, _canonical_page


class CompetitionLinkTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        patcher = patch('research_agent.paths.project_root', return_value=self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def profile(self, competition, **values):
        path = self.root / 'competitions' / competition / 'execution_profile.yaml'
        simple_yaml.dump(values, path)
        return path.parent

    def test_all_six_kaggle_competitions_and_older_registrations(self):
        for slug in ['ts-forecasting','playground-series-s6e1','playground-series-s6e4',
                     'playground-series-s5e5','playground-series-s5e10','playground-series-s5e11',
                     'playground-series-s6e8','titanic']:
            with self.subTest(slug=slug):
                self.profile(slug, platform='kaggle')
                self.assertEqual(competition_page_url(slug), 'https://www.kaggle.com/competitions/' + slug)

    def test_slug_override_and_dacon_identifier(self):
        self.profile('local-name', platform='kaggle', kaggle_competition_slug='ts-forecasting')
        self.assertEqual(competition_page_url('local-name'), 'https://www.kaggle.com/competitions/ts-forecasting')
        self.profile('irrigation', platform='dacon', dacon_competition_id='236716')
        self.assertEqual(competition_page_url('irrigation'), 'https://dacon.io/competitions/official/236716/overview/')

    def test_saved_original_link_preserves_dacon_open_type(self):
        folder = self.profile('dacon-old', platform='dacon', dacon_competition_id='236716')
        (folder / 'overview.md').write_text('Source: https://dacon.io/competitions/open/236716/overview/')
        self.assertEqual(competition_page_url('dacon-old'), 'https://dacon.io/competitions/open/236716/overview/')
        folder = self.profile('historical', platform='external')
        (folder / 'workspace_source.json').write_text(json.dumps({'url': 'https://www.kaggle.com/c/titanic/data'}))
        self.assertEqual(competition_page_url('historical'), 'https://www.kaggle.com/competitions/titanic')

    def test_reference_competitions_in_documents_do_not_override_registered_identity(self):
        folder = self.profile('ts-forecasting', platform='kaggle')
        (folder / 'overview.md').write_text('Related: https://www.kaggle.com/competitions/titanic')
        self.assertEqual(competition_page_url('ts-forecasting'), 'https://www.kaggle.com/competitions/ts-forecasting')
        folder = self.profile('dacon-id', platform='dacon', dacon_competition_id='236716')
        (folder / 'overview.md').write_text('Related: https://www.kaggle.com/competitions/titanic')
        self.assertEqual(competition_page_url('dacon-id'), 'https://dacon.io/competitions/official/236716/overview/')

    def test_no_invented_url_for_local_experiment_and_no_untrusted_links(self):
        self.profile('custom-research', platform='external', competition_url='javascript:alert(1)')
        self.assertIsNone(competition_page_url('custom-research'))
        self.assertIsNone(competition_page_url('../escape'))
        for url in ['https://kaggle.com.evil/competitions/titanic', 'https://www.kaggle.com@evil/competitions/titanic',
                    'http://www.kaggle.com/competitions/titanic', 'https://user:password@www.kaggle.com/competitions/titanic',
                    'https://www.kaggle.com:8443/competitions/titanic', 'https://www.kaggle.com/competitions/evil%22onclick=x']:
            self.assertIsNone(_canonical_page(url))

    def test_dashboard_link_is_available_to_read_only_users_and_opens_new_tab(self):
        self.profile('ts-forecasting', platform='kaggle')
        payload = {'snapshot': {'competition':'ts-forecasting','topic':'Forecasting','latest':{},'best':{}},
                   'experiments': [], 'pending_requests': []}
        markup = web_app.render_home(payload, can_edit=False)
        self.assertIn('class="competition-page-link"', markup)
        self.assertIn('href="https://www.kaggle.com/competitions/ts-forecasting" target="_blank" rel="noopener noreferrer"', markup)
        self.assertEqual(web_app.competition_page_link('custom-research'), '')
