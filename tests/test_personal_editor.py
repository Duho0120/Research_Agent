import http.client
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlencode
from unittest.mock import patch

import pytest
from bs4 import BeautifulSoup
from research_agent import desktop_app, personal_plan_update as jobs
from research_agent.personal_experiment import (FIELDS, save_registration, build_first_plan, load_datasets,
    dataset_registry, edit_dataset, settings_for_planner, load_settings_history, load_registration)
from research_agent.paths import competition_dir
from research_agent.state_db import upsert_trial
from research_agent.cli_app import save_json_atomic, loop_state_path, start_experiment
REAL_RESUME_UPDATE = jobs.resume_update


def test_evaluation_intent_is_revisioned_for_next_trial_and_restorable(editor):
    from research_agent.personal_experiment import save_settings_revision
    from research_agent.evaluation_settings import policy
    _, experiment, _ = editor
    old = settings_for_planner(experiment, 'trial_001')['settings'].copy()
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    save_settings_revision(experiment, {'expected_revision':['0'], 'interest_metrics':['accuracy'],
        'focus_classes':['정상, 병상 이탈'], 'class_metrics':['f1']})
    assert settings_for_planner(experiment, 'trial_001')['settings'] == old
    next_settings = settings_for_planner(experiment, 'trial_002')['settings']
    assert policy(next_settings)['class_metrics'] == [{'key':'f1','objective':'maximize'}]
    assert next_settings['focus_classes'] == '정상, 병상 이탈'
    save_settings_revision(experiment, {'expected_revision':['1'], 'restore_revision':['0']})
    assert settings_for_planner(experiment, 'trial_002')['settings'] == old


@pytest.fixture
def editor(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp('editor')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    monkeypatch.setattr(jobs, 'resume_update', lambda *args: None)
    source = root / 'initial.csv'
    source.write_text('x,label\n1,0\n2,1\n3,0\n4,1\n')
    values = dict.fromkeys(FIELDS, '')
    values.update(title='행동 인식 실험', goal='ST-GCN', success_criteria='Macro F1 and class scores',
                  task_type='classification', metric='Macro F1', direction='maximize', data_type='table',
                  data_path=str(source), data_description='Initial features', sample_unit='one row',
                  label='label', split='fixed split')
    experiment = save_registration(values, build_first_plan(values), confirm=True)
    return root, experiment, source


def test_versioned_data_update_exclusion_preserves_history_and_original(editor):
    root, experiment, source = editor
    original = source.read_bytes()
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    replacement = root / 'new.csv'
    replacement.write_text('x,label\n5,1\n6,0\n')
    edit_dataset(experiment, {'data_revision':['0'], 'dataset_id':['registration-data'], 'dataset_action':['update'],
        'name':['Updated joints'], 'description':['Focus normal and bed exit'], 'path':[str(replacement)]})
    active = load_datasets(experiment)
    assert len(active) == 1 and active[0]['local_path'] == str(replacement)
    assert load_datasets(experiment, trial_id='trial_001')[0]['local_path'] == str(source)
    assert settings_for_planner(experiment, 'trial_002')['datasets'][0]['description'] == 'Focus normal and bed exit'
    edit_dataset(experiment, {'data_revision':['1'], 'dataset_id':[active[0]['id']], 'dataset_action':['exclude']})
    assert load_datasets(experiment) == []
    assert source.read_bytes() == original and replacement.exists()
    assert len(dataset_registry(experiment)['datasets']) == 2
    with pytest.raises(ValueError, match='다른 데이터 변경'):
        edit_dataset(experiment, {'data_revision':['0'], 'dataset_id':['registration-data'], 'dataset_action':['exclude']})


def test_http_editing_visible_and_prepare_button_removed(editor):
    _, experiment, _ = editor
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    with desktop_app.create_server() as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        headers = {'Cookie':f'{server.cookie_name}={server.access_token}'}
        def request(path, fields=None):
            client.request('GET' if fields is None else 'POST', path, body=None if fields is None else urlencode(fields),
                           headers=headers | ({} if fields is None else {'Content-Type':'application/x-www-form-urlencoded'}))
            response = client.getresponse()
            return response.status, response.read().decode('utf-8')
        try:
            url = '/?' + urlencode({'competition':experiment, 'details':'1'})
            status, body = request(url)
            soup = BeautifulSoup(body, 'html.parser')
            form = soup.select_one('form[data-settings-editor]')
            assert form and not form.find_parent('details')
            assert not soup.select_one('form[action="/_desktop/personal-prepare"]')
            assert soup.select_one('[name=dataset_action][value=update]')
            assert soup.select_one('[name=dataset_action][value=exclude]')
            assert request('/_desktop/personal-settings', {'experiment_id':experiment, 'expected_revision':'0',
                'goal':'정상과 병상 이탈 F1에 집중', 'success_criteria':'4클래스 평가, 정상·병상 이탈 F1 중점'})[0] == 303
            assert settings_for_planner(experiment, 'trial_002')['settings']['goal'] == '정상과 병상 이탈 F1에 집중'
            assert settings_for_planner(experiment, 'trial_001')['settings']['goal'] == 'ST-GCN'
            assert '정상과 병상 이탈' in request(url)[1]
            assert jobs.public_status(experiment)['status'] == 'pending'
            assert '계획 갱신 상태' in start_experiment(experiment)
        finally:
            client.close(); server.shutdown(); worker.join(timeout=5)


def test_job_defers_during_active_trial_and_recovers_failure(editor):
    _, experiment, _ = editor
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'running'})
    save_json_atomic(loop_state_path(), {'competition':experiment, 'status':'running', 'current_trial':'trial_001', 'pid':os.getpid()})
    jobs.request_update(experiment)
    with patch('research_agent.personal_runtime.prepare_personal_runtime') as prepare:
        jobs._worker(experiment)
        prepare.assert_not_called()
    assert jobs.public_status(experiment)['status'] == 'waiting'
    save_json_atomic(loop_state_path(), {'competition':experiment, 'status':'completed'})
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    with patch('research_agent.personal_runtime.prepare_personal_runtime', side_effect=ValueError('환경 오류')):
        jobs._worker(experiment)
    assert jobs.public_status(experiment)['status'] == 'failed'
    assert '환경 오류' in jobs.public_status(experiment)['message']
    jobs.request_update(experiment)
    with patch('research_agent.personal_runtime.prepare_personal_runtime', return_value={'status':'ready'}), \
         patch('research_agent.demo_one_cycle.prepare_workspace_trial_plan', return_value={'plan':{'status':'ready'}}) as planner:
        jobs._worker(experiment)
        assert planner.call_args.kwargs['source_trial_id'] == 'trial_001'
    assert jobs.public_status(experiment)['status'] == 'ready'


def test_dashboard_buttons_status_anchor_and_artifact_order(editor):
    _, experiment, _ = editor
    html = f'''<html><head></head><body><input id="current-competition" value="{experiment}">
    <select id="dashboard-experiment"><option value="{experiment}">{experiment} | 행동 인식 실험 | ready</option></select>
    <header class="dashboard-v2-title"><h1>Old</h1><p class="subtitle">{experiment} | 행동 인식 실험</p></header>
    <nav class="dashboard-actions"><button data-open-modal="new-experiment-modal">새 실험</button><a href="/paper-review?competition={experiment}">논문 검토</a></nav>
    <div id="new-experiment-modal"></div><div id="start-request-notice"></div><input id="execution-active" value="1" data-status="running" data-trial="trial_002">
    <section id="experiment-summary"><div id="execution-summary-cards"></div></section>
    <div><button class="artifact-chip">구조</button><button class="artifact-chip">점수</button><button class="artifact-chip">계획</button></div></body></html>'''
    soup = BeautifulSoup(desktop_app.personal_page(html), 'html.parser')
    assert soup.select_one('#experiment-summary #start-request-notice')
    assert not soup.select_one('[data-open-modal="new-experiment-modal"]')
    assert not soup.select_one('#new-experiment-modal')
    assert experiment not in soup.select_one('.dashboard-v2-title').get_text()
    assert soup.select_one('#personal-data-button')
    assert 'personal-primary-action' in soup.select_one('#paper-review-button')['class']
    assert [node.get_text(strip=True) for node in soup.select('.artifact-chip')] == ['계획','구조','점수']


def test_newer_save_is_not_overwritten_by_old_job(editor):
    _, experiment, _ = editor
    first = jobs.request_update(experiment)
    def next_save(*args, **kwargs):
        jobs.request_update(experiment)
        return {'status':'ready'}
    with patch('research_agent.personal_runtime.prepare_personal_runtime', side_effect=next_save), \
         patch('research_agent.demo_one_cycle.prepare_workspace_trial_plan', return_value={'plan':{'status':'ready'}}):
        jobs._worker(experiment)
    saved = json.loads(jobs.job_path(experiment).read_text(encoding='utf-8'))
    assert saved['token'] != first['token'] and saved['status'] == 'pending'


def test_excluding_primary_input_cannot_silently_reuse_it(editor):
    _, experiment, source = editor
    edit_dataset(experiment, {'data_revision':['0'], 'dataset_id':['registration-data'], 'dataset_action':['exclude']})
    from research_agent.personal_runtime import prepare_personal_runtime
    with pytest.raises(ValueError, match='먼저 첨부'):
        prepare_personal_runtime(experiment)
    assert source.exists()


def test_saved_job_resumes_asynchronously_without_training(editor, monkeypatch):
    _, experiment, _ = editor
    jobs.request_update(experiment)
    monkeypatch.setattr(jobs, 'resume_update', REAL_RESUME_UPDATE)
    with patch('research_agent.personal_runtime.prepare_personal_runtime', return_value={'status':'ready'}), \
         patch('research_agent.demo_one_cycle.prepare_workspace_trial_plan', return_value={'plan':{'status':'ready'}}):
        jobs.resume_update(experiment)
        for _ in range(100):
            if jobs.public_status(experiment)['status'] == 'ready': break
            time.sleep(.02)
        assert jobs.public_status(experiment)['status'] == 'ready'


def test_start_does_not_race_with_plan_refresh(editor):
    _, experiment, _ = editor
    jobs.request_update(experiment)
    entered, release = threading.Event(), threading.Event()
    def prepare(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {'status':'ready'}
    with patch('research_agent.personal_runtime.prepare_personal_runtime', side_effect=prepare), \
         patch('research_agent.demo_one_cycle.prepare_workspace_trial_plan', return_value={'plan':{'status':'ready'}}), \
         patch('research_agent.cli_app.subprocess.Popen') as launch:
        worker = threading.Thread(target=jobs._worker, args=(experiment,))
        worker.start()
        try:
            assert entered.wait(3)
            assert '갱신하고 있습니다' in start_experiment(experiment)
            launch.assert_not_called()
        finally:
            release.set(); worker.join(timeout=5)
    assert not worker.is_alive()


@pytest.mark.parametrize('experiment', ['titanic','236716'])
def test_competition_dashboards_keep_submission_and_hide_internal_header_ids(experiment):
    html = f'''<html><head></head><body><input id="current-competition" value="{experiment}">
      <select id="dashboard-experiment"><option value="{experiment}">{experiment} | 대회 예제 | ready</option></select>
      <header class="dashboard-v2-title"><h1>Old</h1><p class="subtitle">{experiment} | 대회 예제</p></header>
      <nav class="dashboard-actions"><button data-open-modal="new-experiment-modal">새 실험</button></nav>
      <button data-submit-trial="trial_001">제출</button></body></html>'''
    soup = BeautifulSoup(desktop_app.personal_page(html), 'html.parser')
    assert experiment not in soup.select_one('.dashboard-v2-title').get_text()
    assert not soup.select_one('[data-open-modal="new-experiment-modal"]')
    assert soup.select_one('[data-submit-trial]')
