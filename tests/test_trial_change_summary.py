import json
from unittest.mock import patch

import pytest
from bs4 import BeautifulSoup

from research_agent.desktop_view import decorate_personal_trial_list
from research_agent.trial_change_summary import TrialChangeSummaries


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    def write(trial, *, base=None, axis='model_hyperparameters:learning_rate_strength',
              settings=None, model='Model', status='completed', tasks=None,
              narrative=None, text='Candidate description', competition='isolated'):
        folder = tmp_path / 'experiments' / competition / trial
        folder.mkdir(parents=True, exist_ok=True)
        plan = {'trial_id': trial, 'source_trial_id': narrative or base, 'code_base_trial_id': base,
                'primary_change_axis': axis, 'candidate': {'description': text}}
        (folder / 'demo_experiment_plan.json').write_text(json.dumps(plan), encoding='utf-8')
        if status:
            internal = folder / 'internal'
            internal.mkdir(exist_ok=True)
            (internal / 'planned_code_base.json').write_text(json.dumps({'code_base_trial_id': base}), encoding='utf-8')
            observation = {'status': status, 'framework': {'fit': {'class_name': model}}, 'tasks': tasks or []}
            if settings:
                observation['tasks'].append({'name': 'model training', 'status': status,
                    'observed': {'role': 'training', 'epoch': 2, **settings}})
            (internal / 'execution_observation.json').write_text(json.dumps(observation), encoding='utf-8')
        return folder
    return write


def markup():
    headers = ['trial', '상태', '인사이트', '기준', 'local', 'submit', 'axis', 'plan', 'best', '제출', '산출물', '상세']
    soup = BeautifulSoup('<table class="trial-table"><thead><tr></tr></thead><tbody><tr></tr></tbody></table>', 'html.parser')
    for header in headers:
        tag = soup.new_tag('th'); tag.string = header; soup.select_one('thead tr').append(tag)
    for value in ['trial_003', '완료', '인사이트', 'trial_002', '.8', '-', 'old_axis', 'old_plan', 'best', '-', '', '']:
        tag = soup.new_tag('td'); tag.string = value; soup.select_one('tbody tr').append(tag)
    for label in ['점수', '계획', '구조']:
        tag = soup.new_tag('a', href='/artifact/' + label, attrs={'class': 'artifact-chip', 'data-artifact-modal': ''})
        tag.string = label; soup.select('tbody td')[10].append(tag)
    button = soup.new_tag('button', attrs={'data-open-trial-detail': '', 'data-trial-id': 'trial_003'})
    button.string = '상세'; soup.select('tbody td')[11].append(button)
    return soup


def test_executed_parameter_delta_uses_code_base_not_narrative(records):
    records('trial_001', settings={'learning_rate': .001})
    records('trial_002', settings={'learning_rate': .0006})
    records('trial_003', base='trial_001', narrative='trial_002', settings={'learning_rate': .00075})
    result = TrialChangeSummaries('isolated').get('trial_003')
    assert result['code_base_trial_id'] == 'trial_001'
    assert result['detail'] == '학습률 0.001 → 0.00075'
    assert result['observed']


def test_planned_change_does_not_claim_execution(records):
    records('trial_001', settings={'learning_rate': .001})
    records('trial_002', base='trial_001', status=None, text='try .0005')
    result = TrialChangeSummaries('isolated').get('trial_002')
    assert result['detail'] == '계획: try .0005'
    assert not result['observed']


def test_failed_or_running_attempt_does_not_claim_completed_change(records):
    records('trial_001', settings={'learning_rate': .001})
    for status in ['running', 'failed']:
        records('trial_002', base='trial_001', settings={'learning_rate': .0005}, status=status)
        result = TrialChangeSummaries('isolated').get('trial_002')
        assert result['detail'].startswith('계획:')
        assert not result['observed']


def test_regression_tree_setting_is_supported_without_patient_specific_rules(records):
    axis = 'model_hyperparameters:max_depth'
    records('trial_001', axis=axis, model='Regressor', settings={'max_depth': 4})
    records('trial_002', base='trial_001', axis=axis, model='Regressor', settings={'max_depth': 6})
    assert TrialChangeSummaries('isolated').get('trial_002')['detail'] == '최대 깊이 4 → 6'


def test_model_replacement_uses_executed_model_names(records):
    axis = 'model_family:replacement'
    records('trial_001', axis=axis, model='Tree')
    records('trial_002', base='trial_001', axis=axis, model='NeuralNet')
    assert TrialChangeSummaries('isolated').get('trial_002')['detail'] == 'Tree → NeuralNet'


def test_observed_new_work_is_distinguished_from_inherited_work(records):
    common = {'name': '기존 정규화', 'status': 'completed', 'observed': {'trial_change': 'normalization'}}
    added = {'name': '중앙값 필터 적용', 'status': 'completed', 'observed': {'trial_change': 'filter'}}
    records('trial_001', axis='preprocessing:filter', tasks=[common])
    records('trial_002', base='trial_001', axis='preprocessing:filter', tasks=[common, added])
    assert TrialChangeSummaries('isolated').get('trial_002')['detail'] == '중앙값 필터 적용'


def test_missing_measurements_are_not_filled_from_plan(records):
    records('trial_001', settings={'learning_rate': .001})
    records('trial_002', base='trial_001', text='learning_rate .002')
    result = TrialChangeSummaries('isolated').get('trial_002')
    assert not result['observed']
    assert result['detail'].startswith('계획 · 적용 미확인:')


def test_other_experiments_do_not_supply_missing_base_values(records):
    records('trial_001', settings={'learning_rate': .02}, competition='other')
    records('trial_002', base='trial_001', settings={'learning_rate': .01})
    assert '기준값 미확인' in TrialChangeSummaries('isolated').get('trial_002')['detail']


def test_refresh_does_not_cache_old_parameters(records):
    records('trial_001', settings={'learning_rate': .001})
    records('trial_002', base='trial_001', settings={'learning_rate': .0007})
    assert '.0007' in TrialChangeSummaries('isolated').get('trial_002')['detail']
    records('trial_002', base='trial_001', settings={'learning_rate': .0008})
    assert '.0008' in TrialChangeSummaries('isolated').get('trial_002')['detail']


def test_all_existing_cells_links_and_controls_survive_decoration(records):
    records('trial_001', settings={'learning_rate': .001})
    records('trial_003', base='trial_001', narrative='trial_002', settings={'learning_rate': .0007})
    soup = markup()
    original_artifacts = sorted(node['href'] for node in soup.select('.artifact-chip'))
    decorate_personal_trial_list(soup, personal=True, competition='isolated')
    cells = soup.select('tbody td')
    assert len(cells) == 12
    assert cells[2].get_text(strip=True) == '인사이트'
    assert cells[8].get_text(strip=True) == 'best'
    assert cells[3].get_text(strip=True) == 'trial_001'
    assert soup.select_one('[data-open-trial-detail]')['data-trial-id'] == 'trial_003'
    assert sorted(node['href'] for node in soup.select('.artifact-chip')) == original_artifacts
    assert [node.get_text() for node in soup.select('.artifact-chip')] == ['계획', '구조', '점수']
    assert soup.select('thead th')[6].get_text() == '변경 내용'
    assert soup.select('thead th')[3].get_text() == '코드 기준'
    assert cells[5].has_attr('hidden') and cells[9].has_attr('hidden')
    assert '학습률 조정' in cells[6].get_text()
    assert '0.0007' not in cells[6].get_text()


def test_desktop_update_endpoint_uses_same_decoration_as_initial_page(records):
    from research_agent.desktop_app import create_server
    from research_agent.web_app import ResearchAgentHandler
    records('trial_001', settings={'learning_rate': .001})
    records('trial_003', base='trial_001', settings={'learning_rate': .0007})
    with create_server() as server:
        handler = server.RequestHandlerClass.__new__(server.RequestHandlerClass)
        with patch.object(ResearchAgentHandler, '_execution_update', return_value={'trials': str(markup())}), \
             patch('research_agent.personal_experiment.load_registration', return_value=None):
            payload = handler._execution_update({'competition': 'isolated'}, 'old-version')
    soup = BeautifulSoup(payload['trials'], 'html.parser')
    assert soup.select_one('.trial-change-detail').get_text() == '학습률 조정'
    assert soup.select_one('[data-open-trial-detail]')


def test_shared_web_table_is_unchanged_until_desktop_decoration(records):
    soup = markup()
    assert not soup.select('[data-change-summaries]')
    assert soup.select('thead th')[6].get_text() == 'axis'
