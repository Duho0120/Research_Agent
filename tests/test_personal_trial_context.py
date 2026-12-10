import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from research_agent import personal_runtime as runtime
from research_agent.personal_experiment import FIELDS, add_dataset, build_first_plan, save_registration, save_settings_revision, settings_for_planner
from research_agent.personal_trial_context import frozen_context, seal_execution_context
from research_agent.execution_profile import load_execution_profile
from research_agent.paths import trial_dir
from research_agent.state_db import upsert_trial, state_db_connection, default_db_path
from research_agent.state_db_sync import sync_competition_state_db
from research_agent.trial_decision import write_trial_decision_card


def group_file(folder, number):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'scenario{number}_C1.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_idx', 'nose_x', 'nose_y', 'label'])
        for frame in range(100):
            writer.writerow([frame, frame % 4, number, frame % 4])
    return path


@pytest.fixture
def personal(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp('ctx')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    # Probe-only stub: child execution in integration tests still uses real subprocesses.
    monkeypatch.setattr(runtime, 'subprocess', SimpleNamespace(
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stderr=''),
        TimeoutExpired=subprocess.TimeoutExpired))
    data = root / 'data'
    for number in range(6):
        group_file(data, number)
    values = dict.fromkeys(FIELDS, '')
    values.update(title='Isolated trial context', goal='ST-GCN baseline', task_type='classification',
                  success_criteria='Macro F1 and class scores', metric='Macro F1', direction='maximize',
                  data_type='table', data_description='joints', sample_unit='30 frames, step 5 frames',
                  label='label', split='fixed scenario groups')
    experiment = save_registration(values, build_first_plan(values), confirm=True)
    add_dataset(experiment, {'name':'joints', 'path':str(data), 'description':'baseline', 'scope':'baseline'})
    runtime.prepare_personal_runtime(experiment, python=sys.executable, trial_id='trial_001', freeze=True)
    return root, experiment, values


def test_retry_restores_conditions_and_defers_new_settings_and_data(personal):
    root, experiment, _ = personal
    original = frozen_context(experiment, 'trial_001')
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'failed'})
    save_settings_revision(experiment, {'expected_revision':['0'], 'goal':['Focus normal and bed exit'], 'metric':['Accuracy']})
    addition = root / 'extra'
    group_file(addition, 6)
    add_dataset(experiment, {'name':'additional', 'path':str(addition), 'description':'next trial only', 'scope':'followup'})
    workspace = Path(original['profile']['project_root'])
    (workspace / 'data_loader.py').write_text('# unrelated workspace change', encoding='utf-8')
    runtime.prepare_personal_runtime(experiment, trial_id='trial_001', freeze=True)
    assert load_execution_profile(experiment)['metric'] == 'macro_f1'
    assert json.loads((workspace / 'data/manifest.json').read_text(encoding='utf-8')) == original['manifest']
    assert (workspace / 'data_loader.py').read_text(encoding='utf-8') == original['loader']
    assert settings_for_planner(experiment, 'trial_001')['settings']['goal'] == 'ST-GCN baseline'
    runtime.prepare_personal_runtime(experiment, python=sys.executable, trial_id='trial_002', freeze=True)
    following = frozen_context(experiment, 'trial_002')
    assert following['profile']['metric'] == 'accuracy'
    assert following['planner_context']['settings']['goal'] == 'Focus normal and bed exit'
    assert len(following['manifest']['files']) == 7
    old = {item['group']:item['split'] for item in original['manifest']['files']}
    assert all(old[item['group']] == item['split'] for item in following['manifest']['files'] if item['group'] in old)
    assert following['comparison_id'] != original['comparison_id']


def test_goal_change_retains_evaluation_condition_but_invalidates_plan(personal):
    _, experiment, _ = personal
    first = frozen_context(experiment, 'trial_001')
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    save_settings_revision(experiment, {'expected_revision':['0'], 'goal':['Focus normal and bed exit']})
    from scripts import generic_workspace_auto_loop as loop
    args = SimpleNamespace(competition=experiment, model='test', provider='openai', allow_api=False,
                           trial_llm_calls=None, strategy_calls_today=None)
    with patch.object(loop, 'has_coding_plan', return_value=True), patch.object(loop, '_paper_review_pending', return_value=False), \
         patch.object(loop, 'load_json', return_value={'personal_settings_revision':0, 'personal_input_revision':'old'}), \
         patch.object(loop, 'prepare_workspace_trial_plan', return_value={'status':'planned'}) as planner:
        loop.prepare_trial_for_code(args, 'trial_002')
        assert planner.call_args.kwargs['force_replan'] is True
    runtime.prepare_personal_runtime(experiment, python=sys.executable, trial_id='trial_002', freeze=True)
    following = frozen_context(experiment, 'trial_002')
    assert first['comparison_id'] == following['comparison_id']
    assert first['planner_context']['input_revision'] != following['planner_context']['input_revision']


def test_source_mutation_blocks_retry_and_accepted_loader_is_preserved(personal):
    root, experiment, _ = personal
    profile = load_execution_profile(experiment)
    with pytest.raises(ValueError, match='실행 설정'):
        seal_execution_context(experiment, 'trial_001', {**profile, 'metric':'accuracy'})
    loader = Path(profile['project_root']) / 'data_loader.py'
    loader.write_text(loader.read_text(encoding='utf-8') + '\n# accepted data-loading revision\n', encoding='utf-8')
    sealed = seal_execution_context(experiment, 'trial_001', profile)
    (Path(profile['project_root']) / 'reference_pipeline.py').write_text('# unrelated reference', encoding='utf-8')
    runtime.prepare_personal_runtime(experiment, trial_id='trial_001', freeze=True)
    assert loader.read_text(encoding='utf-8') == sealed['loader']
    assert not (Path(profile['project_root']) / 'reference_pipeline.py').exists()
    source = root / 'data/scenario0_C1.csv'
    source.write_text(source.read_text(encoding='utf-8') + '100,0,0,0\n')
    with pytest.raises(ValueError, match='변경되거나'):
        runtime.prepare_personal_runtime(experiment, trial_id='trial_001', freeze=True)
    with pytest.raises(ValueError, match='원본 데이터'):
        seal_execution_context(experiment, 'trial_001', profile)


def test_table_partition_stays_fixed_when_files_added(tmp_path_factory):
    root = tmp_path_factory.mktemp('rows')
    values = {'sample_unit':'one row', 'label':'label', 'task_type':'classification'}
    first = root / 'first.csv'
    first.write_text('feature,label\n' + ''.join(f'{i},{i%2}\n' for i in range(20)))
    before = runtime._build_manifest([first], values)
    second = root / 'second.csv'
    second.write_text('feature,label\n' + ''.join(f'{i},{i%2}\n' for i in range(20,40)))
    after = runtime._build_manifest([first, second], values, previous=before)
    assert before['files'][0]['row_splits'] == after['files'][0]['row_splits']


def write_score(experiment, trial, score, condition):
    metrics = {'competition':experiment, 'trial_id':trial, 'cv_score':score, 'metric':'macro_f1',
               'objective':'maximize', 'personal_comparison_id':condition}
    (trial_dir(experiment, trial) / 'metrics.json').parent.mkdir(parents=True, exist_ok=True)
    (trial_dir(experiment, trial) / 'metrics.json').write_text(json.dumps(metrics))
    return write_trial_decision_card(experiment, trial, metrics=metrics, plan={'plan_type':'initial_pipeline_plan'})


def test_comparison_and_sqlite_best_are_separated_by_condition(personal):
    _, experiment, _ = personal
    first = write_score(experiment, 'trial_001', .9, 'condition-A')
    different = write_score(experiment, 'trial_002', .4, 'condition-B')
    assert different['decision'] == 'baseline_established'
    assert different['local_delta'] is None
    assert different['excluded_comparison_trials'] == ['trial_001']
    comparable = write_score(experiment, 'trial_003', .5, 'condition-B')
    assert comparable['previous_local_score'] == .4
    assert comparable['local_delta'] == pytest.approx(.1)
    sync_competition_state_db(experiment)
    with state_db_connection(default_db_path()) as connection:
        rows = connection.execute('SELECT trial_id FROM trial_scores WHERE competition_id=? AND is_best_local=1', [experiment]).fetchall()
    assert [row['trial_id'] for row in rows] == ['trial_003']
    from research_agent.agents.result_analyst import evaluate_trial
    assert evaluate_trial(experiment, 'trial_002')['cv_improved'] is None


def test_data_additions_invalidate_plan_without_setting_revision(personal):
    root, experiment, _ = personal
    before = settings_for_planner(experiment, 'trial_002')
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'completed'})
    extra = root / 'more'
    group_file(extra, 8)
    add_dataset(experiment, {'name':'more', 'path':str(extra), 'description':'additional joints', 'scope':'followup'})
    after = settings_for_planner(experiment, 'trial_002')
    assert before['settings_revision'] == after['settings_revision']
    assert before['input_revision'] != after['input_revision']
    assert len(settings_for_planner(experiment, 'trial_001')['datasets']) == 1


def test_cli_retry_launches_original_trial_without_submission(personal):
    _, experiment, _ = personal
    from research_agent import cli_app
    upsert_trial({'competition_id':experiment, 'trial_id':'trial_001', 'status':'failed'})
    save_settings_revision(experiment, {'expected_revision':['0'], 'metric':['Accuracy']})
    with patch.object(cli_app, '_resolve_start_trial', return_value='trial_001'), \
         patch.object(cli_app.subprocess, 'Popen', return_value=SimpleNamespace(pid=12345)) as launch:
        message = cli_app.start_experiment(experiment)
    assert '자동 실험을 시작' in message
    assert load_execution_profile(experiment)['metric'] == 'macro_f1'
    assert '--submit' not in launch.call_args.args[0]
    assert 'trial_001' in launch.call_args.args[0]


def test_unverified_historical_scores_are_not_automatic_comparators(personal):
    _, experiment, _ = personal
    write_score(experiment, 'trial_001', .99, None)
    new = write_score(experiment, 'trial_002', .4, 'verified-condition')
    assert new['comparison_status'] == 'new_baseline'
    assert new['previous_local_score'] is None
    assert new['decision'] == 'baseline_established'
    assert new['excluded_comparison_trials'] == ['trial_001']


def test_display_cleanup_keeps_prior_best_in_decision_and_sqlite(personal):
    from copy import deepcopy
    from research_agent.personal_trial_context import context_path, comparison_id
    _, experiment, _ = personal
    first = frozen_context(experiment, 'trial_001')
    write_score(experiment, 'trial_001', .6235, first['comparison_id'])
    next_context = deepcopy(first)
    next_context['trial_id'] = 'trial_002'
    next_context['profile']['class_label_names'] = {'0':'normal', '1':'exit'}
    # Reproduce old releases where display cleanup generated a different ID.
    next_context['comparison_id'] = 'legacy-id-after-display-cleanup'
    context_path(experiment,'trial_002').parent.mkdir(parents=True,exist_ok=True)
    context_path(experiment,'trial_002').write_text(json.dumps(next_context))
    card = write_score(experiment, 'trial_002', .6151, next_context['comparison_id'])
    assert card['comparison_status'] == 'comparable'
    assert card['best_local_score'] == .6235
    assert card['recommended_base_trial'] == 'trial_001'
    assert card['decision'] != 'baseline_established'
    sync_competition_state_db(experiment)
    with state_db_connection(default_db_path()) as connection:
        rows=connection.execute('SELECT trial_id FROM trial_scores WHERE competition_id=? AND is_best_local=1',[experiment]).fetchall()
    assert [row['trial_id'] for row in rows] == ['trial_001']
