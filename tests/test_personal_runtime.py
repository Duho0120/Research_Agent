import csv
import json
from pathlib import Path
import sys

from research_agent import simple_yaml
from research_agent.personal_experiment import FIELDS, add_dataset, build_first_plan, save_registration
from research_agent.personal_runtime import prepare_personal_runtime
from research_agent.execution_profile import load_execution_profile
from research_agent.paths import competition_dir, trial_dir
from research_agent.workspace_next_gate import plan_next_workspace_trial
from research_agent.state_db_sync import sync_competition_state_db
from research_agent.state_db import get_trial_summary
from scripts import generic_workspace_auto_loop as loop


def test_known_legacy_loader_is_archived_and_split_metadata_repaired(tmp_path,monkeypatch):
    import hashlib
    from research_agent import personal_runtime
    from research_agent.personal_trial_context import frozen_context
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path/'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    data=tmp_path/'data.csv';data.write_text('x,label\n1,0\n2,1\n3,0\n4,1\n',encoding='utf-8')
    values=dict.fromkeys(FIELDS,'')
    values.update(title='Legacy loader fixture',goal='Compare local models',task_type='classification',success_criteria='Macro-F1',metric='Macro F1',direction='maximize',data_type='table',data_path=str(data),data_description='Synthetic rows',sample_unit='one row',label='label',split='fixed')
    experiment=save_registration(values,build_first_plan(values),confirm=True)
    prepare_personal_runtime(experiment,python=sys.executable)
    workspace=Path(load_execution_profile(experiment)['project_root'])
    legacy=b'def label_keys():return ["label"]\ndef load_samples(data_dir,split):return []\n'
    (workspace/'data_loader.py').write_bytes(legacy)
    monkeypatch.setattr(personal_runtime,'LEGACY_LOADER_HASHES',{hashlib.sha256(legacy).hexdigest()})
    prepare_personal_runtime(experiment,python=sys.executable,trial_id='trial_001',freeze=True)
    assert '__split' in (workspace/'data_loader.py').read_text(encoding='utf-8')
    assert next(workspace.glob('data_versions/loader-v1-*/data_loader.py')).read_bytes()==legacy
    assert frozen_context(experiment,'trial_001')['planner_context']['runtime_migrations']


def test_first_plan_visible_before_execution_and_preserves_agent_plan(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp('firstplan')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    from research_agent.personal_experiment import write_first_plan_document, save_settings_revision
    from research_agent.web_app import trial_artifact_links
    values = dict.fromkeys(FIELDS, '')
    values.update(title='Baseline', goal='Train ST-GCN', task_type='classification',
                  success_criteria='Macro F1 and bed-exit Recall', metric='Macro F1', direction='maximize',
                  data_type='table', data_description='Joints only; exclude ROI', sample_unit='30 frames',
                  label='label', split='Keep scenario groups together')
    experiment = save_registration(values, build_first_plan(values), confirm=False)
    path = trial_dir(experiment, 'trial_001') / 'user_view/01_plan.ko.md'
    assert not path.exists()
    save_registration(values, build_first_plan(values), confirm=True, experiment_id=experiment)
    assert 'ST-GCN' in path.read_text(encoding='utf-8')
    assert 'bed-exit Recall' in path.read_text(encoding='utf-8')
    assert '높을수록 좋음' in path.read_text(encoding='utf-8')
    assert 'data-open-artifact=' in trial_artifact_links(experiment, 'trial_001', planned=True)
    data = root / 'samples.csv'
    data.write_text('id,label\n1,0\n', encoding='utf-8')
    add_dataset(experiment, {'name': 'joints', 'description': 'baseline joints', 'scope': 'baseline', 'path': str(data)})
    assert 'baseline joints' in path.read_text(encoding='utf-8')
    save_settings_revision(experiment, {'expected_revision': ['0'], 'goal': ['Train improved ST-GCN']})
    assert 'Train improved ST-GCN' in path.read_text(encoding='utf-8')
    (path.parent.parent / 'demo_experiment_plan.json').write_text('{}', encoding='utf-8')
    path.write_text('Agent-authored execution plan', encoding='utf-8')
    assert write_first_plan_document(experiment) is None
    assert path.read_text(encoding='utf-8') == 'Agent-authored execution plan'


def test_manually_set_timeout_survives_a_later_prepare_call(tmp_path_factory, monkeypatch):
    """prepare_personal_runtime rebuilds execution_profile.yaml from the
    registration/plan data on every call (e.g. each time a dataset is
    edited). timeout_seconds is not part of that data -- it is a separate,
    manually-set execution limit that lives only in the profile file -- so a
    naive rebuild silently wipes it back out. It must survive."""
    root = tmp_path_factory.mktemp('timeout')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    source = root / 'initial.csv'
    source.write_text('x,label\n1,0\n2,1\n3,0\n4,1\n')
    values = dict.fromkeys(FIELDS, '')
    values.update(title='Synthetic timeout test', goal='Fixed-timeout run', success_criteria='Macro F1',
                  task_type='classification', metric='Macro F1', direction='maximize', data_type='table',
                  data_path=str(source), data_description='Synthetic test only', sample_unit='one row',
                  label='label', split='fixed split')
    experiment = save_registration(values, build_first_plan(values), confirm=True)
    prepare_personal_runtime(experiment, python=sys.executable)
    profile_path = competition_dir(experiment) / 'execution_profile.yaml'
    profile = simple_yaml.load(profile_path)
    assert 'timeout_seconds' not in profile
    profile['timeout_seconds'] = 45
    simple_yaml.dump(profile, profile_path)
    prepare_personal_runtime(experiment, python=sys.executable)
    assert load_execution_profile(experiment)['timeout_seconds'] == 45


def test_personal_execution_and_next_trial(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp('runtime')
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    monkeypatch.setenv('RESEARCH_AGENT_DESKTOP_PAPER', '0')
    monkeypatch.setattr(loop, 'STATE_PATH', root / 'runtime' / 'loop.json')
    monkeypatch.setattr(loop, 'RUNTIME_DIR', root / 'runtime')
    data = root / 'data'
    data.mkdir()
    for group in range(6):
        for view in (1, 2):
            with (data / f'scenario{group}_C{view}.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['frame_idx', 'nose_x', 'nose_y', 'label', 'roi_x1'])
                for frame in range(100):
                    label = frame % 4
                    writer.writerow([frame, label, group, label, 500])
    values = dict.fromkeys(FIELDS, '')
    values.update(title='Synthetic action classification', goal='Use ST-GCN', task_type='classification',
                  success_criteria='Macro F1 and class Recall', metric='Macro F1, F1', direction='maximize',
                  interest_metrics='accuracy', focus_classes='0, 1', class_metrics='f1',
                  data_type='table', data_description='Joint windows', sample_unit='30 frames', label='label', split='Scenario groups')
    experiment = save_registration(values, build_first_plan(values), confirm=True)
    add_dataset(experiment, {'name':'joints','path':str(data),'description':'Synthetic test only','scope':'baseline'})
    ready = prepare_personal_runtime(experiment, python=sys.executable)
    assert ready['status'] == 'ready', ready
    document = (trial_dir(experiment, 'trial_001') / 'user_view/01_plan.ko.md').read_text(encoding='utf-8')
    assert '12개' in document and '학습 그룹' in document
    profile = load_execution_profile(experiment)
    workspace = Path(profile['project_root'])
    manifest = json.loads((workspace / 'data/manifest.json').read_text(encoding='utf-8'))
    assert 'roi_x1' not in manifest['feature_columns']
    assert len({r['group'] for r in manifest['files'] if r['split']=='train'} &
               {r['group'] for r in manifest['files'] if r['split']=='holdout'}) == 0
    loader = workspace / 'data_loader.py'
    loader.write_text(loader.read_text(encoding='utf-8') + '\n# accepted loader revision\n', encoding='utf-8')
    prepare_personal_runtime(experiment, python=sys.executable)
    assert '# accepted loader revision' in loader.read_text(encoding='utf-8')
    (workspace / 'model.py').write_text('''
def fit(samples):
    return None
def predict(fitted, sample):
    assert 'label' not in sample
    return {'label': int(sample['sequence'][-1][0])}
''')
    for number in (1, 2):
        trial = f'trial_{number:03}'
        result = loop.run_one_trial(experiment, trial, submit=False, kaggle_slug=None,
                                    poll_attempts=1, poll_interval_seconds=0, code_writer=False)
        assert result['status'] == 'completed', result
        metrics = json.loads((trial_dir(experiment, trial) / 'metrics.json').read_text(encoding='utf-8'))
        assert metrics['cv_score'] == 1.0
        assert len(metrics['classification_report']['classes']) == 4
        assert metrics['metrics']['accuracy'] == 1.0
        assert metrics['evaluation_display']['focus_classes'] == (['0', '1'] if number == 1 else ['2'])
        assert not (workspace / 'outputs/submission.csv').exists()
        sync_competition_state_db(experiment)
        assert get_trial_summary(experiment, trial)['local_score'] == 1.0
        if number == 1:
            from research_agent.personal_experiment import save_settings_revision
            save_settings_revision(experiment, {'expected_revision':['0'], 'focus_classes':['2']})
            assert json.loads((trial_dir(experiment, trial) / 'metrics.json').read_text(encoding='utf-8')) == metrics
        following = plan_next_workspace_trial(experiment, trial, f'trial_{number+1:03}', allow_api=False)
        assert following['status'].startswith('planned'), following
