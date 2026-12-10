import copy
import hashlib
import json
from pathlib import Path

import pytest

from research_agent import personal_data_loader as loader
from research_agent.personal_input_contract import (
    apply_input_requirements, catalog_from_manifest, default_features, framework_loader,
)
from research_agent.personal_trial_context import comparison_id, frozen_context


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    csv=tmp_path/'sensor.csv'
    csv.write_text('frame_idx,nose_x,nose_y,nose_conf,calibration,subject_id,label\n'
                   '2,20,21,.9,102,p1,1\n0,0,1,.8,100,p1,0\n1,10,11,.7,101,p1,0\n',encoding='utf-8')
    root=tmp_path/'workspace';(root/'data').mkdir(parents=True)
    manifest={'layout':'skeleton','task_type':'classification','target_column':'label',
              'feature_columns':['nose_x','nose_y','nose_conf'],'window_size':2,'step_size':1,'labels':[0,1],
              'files':[{'path':str(csv),'sha256':hashlib.sha256(csv.read_bytes()).hexdigest(),
                        'id':'sensor','group':'group-a','split':'train','target':'label'}]}
    (root/'data/manifest.json').write_text(json.dumps(manifest))
    (root/'data_loader.py').write_text(Path(loader.__file__).read_text(encoding='utf-8'),encoding='utf-8')
    profile={'platform':'local_research','project_root':str(root),'metric':'macro_f1','objective':'maximize',
             'target_keys':['label'],'classification_labels':[0,1],'split_strategy':'predefined','split_seed':42}
    folder=tmp_path/'competitions/example';folder.mkdir(parents=True)
    (folder/'execution_profile.yaml').write_text(json.dumps(profile))
    monkeypatch.setattr('research_agent.personal_experiment.settings_for_planner',
                        lambda *args:{'settings_revision':0,'settings':{},'datasets':[]})
    return tmp_path,root,manifest,profile


def test_catalog_keeps_unused_inputs_and_no_values(experiment):
    _,_,manifest,_=experiment
    catalog=catalog_from_manifest(manifest)
    assert catalog['columns']['calibration']['role']=='available'
    assert catalog['columns']['subject_id']['role']=='identifier'
    assert catalog['columns']['label']['role']=='target'
    assert catalog['columns']['calibration']['dtype']=='number'
    assert 'p1' not in json.dumps(catalog)
    assert default_features(['nose_x','nose_y','nose_conf','roi_x1','roi_y1','label'],'label','skeleton')==['nose_x','nose_y','nose_conf']
    assert 'roi_x1' in default_features(['x','roi_x1','label'],'label','table')


def test_binding_aligns_context_preserves_features_and_evaluation(experiment):
    _,root,manifest,profile=experiment
    before=loader.load_samples(root/'data','train')
    original_loader=(root/'data_loader.py').read_text(encoding='utf-8')
    plan={'input_requirements':{'metadata_columns':['calibration'],'purpose':'sensor calibration'}}
    receipt=apply_input_requirements('example','trial_001',plan)
    after=loader.load_samples(root/'data','train')
    assert [sample['context']['calibration'] for sample in after]==[[100,101],[101,102]]
    assert [{k:v for k,v in sample.items() if k!='context'} for sample in after]==before
    saved=frozen_context('example','trial_001')
    assert saved['manifest']['feature_columns']==manifest['feature_columns']
    assert comparison_id(profile,manifest,original_loader)==saved['comparison_id']
    assert receipt['evaluation_condition_preserved']
    assert apply_input_requirements('example','trial_001',plan)['changed'] is False
    assert Path(receipt['archive'],'manifest.json').exists()


@pytest.mark.parametrize('requirements,match',[
    ({'metadata_columns':['label']},'Target leakage'),
    ({'feature_columns':['label']},'Target leakage'),
    ({'feature_columns':['subject_id']},'Identifier'),
    ({'metadata_columns':['absent']},'not available'),
    ({'metadata_columns':['calibration','calibration']},'unique'),
    ({'path':'arbitrary.csv'},'Unsupported'),
])
def test_invalid_requests_never_mutate(experiment,requirements,match):
    _,root,_,_=experiment
    before=(root/'data/manifest.json').read_bytes()
    with pytest.raises(ValueError,match=match):
        apply_input_requirements('example','trial_001',{'input_requirements':requirements})
    assert (root/'data/manifest.json').read_bytes()==before


def test_partial_schema_custom_loader_and_executed_trial_block(experiment):
    temp,root,manifest,_=experiment
    contract={'input_requirements':{'metadata_columns':['calibration']}}
    manifest['data_catalog']=catalog_from_manifest(manifest)
    manifest['data_catalog']['columns']['calibration']['files_present']=0
    (root/'data/manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='missing in some'):apply_input_requirements('example','trial_001',contract)
    manifest.pop('data_catalog');(root/'data/manifest.json').write_text(json.dumps(manifest))
    old=(root/'data_loader.py').read_text(encoding='utf-8')
    (root/'data_loader.py').write_text('# custom\n'+old,encoding='utf-8')
    with pytest.raises(ValueError,match='Customized'):apply_input_requirements('example','trial_001',contract)
    (root/'data_loader.py').write_text(old,encoding='utf-8')
    trial=temp/'experiments/example/trial_001';trial.mkdir(parents=True)
    (trial/'metrics.json').write_text('{}')
    with pytest.raises(ValueError,match='executed trial'):apply_input_requirements('example','trial_001',contract)


def test_binding_rolls_back_all_runtime_files_on_failure(experiment,monkeypatch):
    temp,root,_,_=experiment
    paths=[root/'data/manifest.json',root/'data_loader.py',temp/'competitions/example/execution_profile.yaml']
    before={path:path.read_bytes() for path in paths}
    def fail(*args,**kwargs):raise OSError('simulated interrupted freeze')
    monkeypatch.setattr('research_agent.personal_trial_context.freeze_context',fail)
    with pytest.raises(OSError):apply_input_requirements('example','trial_001',{'input_requirements':{'metadata_columns':['calibration']}})
    assert all(path.read_bytes()==value for path,value in before.items())
    assert frozen_context('example','trial_001') is None


def test_table_regression_context_and_leakage_guard(experiment):
    _,root,manifest,_=experiment
    manifest.update(layout='table',task_type='regression',input_contract={'metadata_columns':['calibration']})
    manifest['files'][0]['row_splits']=['train','holdout','train']
    (root/'data/manifest.json').write_text(json.dumps(manifest))
    samples=loader.load_samples(root/'data','train')
    assert samples[0]['context']=={'calibration':102}
    assert samples[0]['label']==1.0
    manifest['feature_columns']=['label'];(root/'data/manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='Target columns'):loader.load_samples(root/'data','train')
    with pytest.raises(ValueError,match='Nonfinite'):loader._context_value('1e999')


def test_only_trusted_adapters_share_evaluation_identity(experiment):
    _,_,manifest,profile=experiment
    source=Path(loader.__file__).read_text(encoding='utf-8')
    assert framework_loader(source)
    changed=copy.deepcopy(manifest);changed['input_contract']={'metadata_columns':['calibration']}
    changed['feature_columns']=['nose_x']
    assert comparison_id(profile,manifest,source)==comparison_id(profile,changed,source)
    for key,value in [('window_size',3),('labels',[1,0])]:
        different={**changed,key:value}
        assert comparison_id(profile,manifest,source)!=comparison_id(profile,different,source)
    assert comparison_id(profile,manifest,source)!=comparison_id(profile,manifest,source+'\n# custom')


def test_both_planner_paths_receive_catalog_and_binding_instructions():
    from research_agent.demo_one_cycle import build_demo_plan_payload,build_delta_plan_payload
    context={'personal_settings':{'settings_revision':0},'data_profile':{
        'data_catalog':{'columns':{'calibration':{'role':'available'}}}}}
    for build in (build_demo_plan_payload,build_delta_plan_payload):
        payload=json.dumps(build(context,model='test'))
        assert 'calibration' in payload
        assert 'input_requirements' in payload


def test_code_writer_binds_inputs_before_model_handoff(experiment):
    from research_agent.contract_coding import build_contract_handoff
    temp,root,_,_=experiment
    folder=temp/'experiments/example/trial_001';folder.mkdir(parents=True)
    (folder/'demo_experiment_plan.json').write_text(json.dumps(
        {'input_requirements':{'metadata_columns':['calibration'],'purpose':'calibrate sensor'}}))
    handoff=build_contract_handoff('example','trial_001',plan='Calibrate using the sensor context',primary_axis='preprocessing')
    assert handoff['allowed_paths']==['model.py']
    assert 'Actual bound input contract:' in handoff['prompt']
    assert 'calibration' in handoff['prompt']
    assert 'sample["context"]' in handoff['prompt']
    assert 'context' in loader.load_samples(root/'data','train')[0]


def test_feature_change_keeps_existing_context_when_not_overridden(experiment):
    _,root,_,_=experiment
    apply_input_requirements('example','trial_001',{'input_requirements':{'metadata_columns':['calibration']}})
    apply_input_requirements('example','trial_002',{'input_requirements':{'feature_columns':['nose_x','nose_y']}})
    sample=loader.load_samples(root/'data','train')[0]
    assert sample['context']['calibration']==[100,101]
    assert len(sample['sequence'][0])==2


def test_identifier_role_cannot_be_hidden_by_previous_feature_selection(experiment):
    _,_,manifest,_=experiment
    manifest['feature_columns'].append('subject_id')
    assert catalog_from_manifest(manifest)['columns']['subject_id']['role']=='identifier'
