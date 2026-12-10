import ast
from copy import deepcopy
import json
from unittest.mock import patch

from bs4 import BeautifulSoup
from execution_core.pipeline_observer import Reporter, Transformer
from execution_core.progress_metadata import feature_summary, label_names_from_text
from research_agent.progress_timeline import render_timeline
from research_agent.workflow_progress import record_transition


def task(key, role=None, **values):
    return {'task_id':key,'work_id':key,'name':key,'source':'pipeline_report',
            'status':'completed','observed':dict(values, **({'role':role} if role else {}))}


def test_explanatory_groups_and_scoped_legacy_values_do_not_rewrite_evidence():
    features=[name+'_'+suffix for name in ['nose','left_eye'] for suffix in ['x','y','conf']]
    observation={'status':'completed','progress_context':{'class_label_names':{'説明 0':'정상','1':'병상 이탈.'}},'tasks':[
        {**task('writing_model',code_models=['TinyGCN']),'source':'loop'},
        task('sample_construction',input_features=features,window_size=30,stride=5,n_samples=8640),
        task('old_csv','csv',input_features=features,n_samples=8625,rows_processed=100,operations_processed=576),
        task('class_distribution','distribution',class_counts=[323,252]),
        task('train','training',model_name='TinyGCN',epoch=30,epochs=30,loss=.31,accuracy=.8941,device='cpu'),
        task('score',metric='macro_f1',cv_score=.6235),
    ]}
    before=deepcopy(observation)
    text=BeautifulSoup(render_timeline(observation),'html.parser').get_text('\n')
    assert 'TinyGCN 모델 코드 작성 완료' in text
    assert '좌표 지점 2개' in text and '총 6개 특성' in text and 'nose_x' not in text
    assert '8,640' in text and '8625' not in text and '8,625' not in text and '읽은 행 100' not in text
    assert '정상 323' in text and '병상 이탈 252' in text
    assert text.index('[계획·코드 준비]')<text.index('[데이터 구성]')<text.index('[전처리·모델 구성]')<text.index('[학습·평가]')
    assert 'Macro-F1' in text and '사용 장치 cpu' in text
    assert observation==before


def test_unknown_feature_semantics_and_regression_do_not_borrow_classification_details():
    assert feature_summary(['revenue','date','<script>'])=='입력 특성 3개'
    record={'status':'running','tasks':[dict(task('train','training',model_name='Ridge',epochs=4),status='running')]}
    html=render_timeline(record)
    assert 'Ridge 학습 진행 중' in html and 'data-progress-dots' in html
    assert 'Loss' not in html and '검증' not in html and '정상' not in html and 'F1' not in html
    record['tasks'][0].update(status='failed',observed={'error':'synthetic <error>'})
    html=render_timeline(record)
    assert 'data-progress-dots' not in html and '&lt;error&gt;' in html
    assert '[데이터 구성]' not in html


def test_loader_row_totals_are_measured_over_files_not_last_file_or_sample_accumulator(tmp_path):
    (tmp_path/'a.csv').write_text('frame_idx\n2\n1\n',encoding='utf-8')
    (tmp_path/'b.csv').write_text('frame_idx\n3\n2\n1\n',encoding='utf-8')
    source='''import csv
from pathlib import Path
def load_samples(data_dir, split):
    samples=[]
    for filename in ['a.csv','b.csv']:
        with (Path(data_dir)/filename).open() as stream:
            rows=list(csv.DictReader(stream))
        rows.sort(key=lambda row: int(row['frame_idx']))
        samples.extend(rows)
    return samples
'''
    transformer=Transformer('data_loader',source)
    tree=transformer.visit(ast.parse(source));ast.fix_missing_locations(tree)
    namespace={'__ra_progress_observer__':Reporter()};exec(compile(tree,'loader.py','exec'),namespace)
    events=[]
    with patch('execution_core.pipeline_observer.report_task',side_effect=lambda key,name,status,**values:events.append((status,values))):
        assert len(namespace['load_samples'](tmp_path,'train'))==5
    completed=[values for status,values in events if status=='completed']
    assert len(completed)==2
    assert all(values['rows_processed']==5 and values['operations_processed']==2 for values in completed)
    assert all('n_samples' not in values and values['measurement_scope']=='file_operations_total' for values in completed)


def test_code_boundary_metadata_and_retries_are_durable_and_distinct(tmp_path,monkeypatch):
    from research_agent import simple_yaml
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    workspace=tmp_path/'workspace';(workspace/'data').mkdir(parents=True)
    (workspace/'model.py').write_text('class Baseline: pass\ndef fit(samples):\n    model=Baseline()\n    return model\n')
    (workspace/'data/manifest.json').write_text(json.dumps({'layout':'skeleton','feature_columns':['x'],'window_size':10,'step_size':2}))
    simple_yaml.dump({'project_root':str(workspace),'data_dir':'data'},tmp_path/'competitions/example/execution_profile.yaml')
    state={'competition':'example','current_trial':'trial_001','status':'running','phase':'initializing_data_loader'}
    record_transition({},state)
    first={**state,'phase':'writing_model','code_writer_attempt':1};record_transition(state,first)
    second={**first,'code_writer_attempt':2};record_transition(first,second)
    executing={**second,'phase':'executing'};record_transition(second,executing)
    path=tmp_path/'experiments/example/trial_001/internal/workflow_progress.json'
    restored=json.loads(path.read_text(encoding='utf-8'))
    loader,failed,success,_=restored['tasks']
    assert loader['observed']['window_size']==10 and loader['observed']['stride']==2
    assert failed['status']=='interrupted' and 'code_models' not in failed['observed']
    assert success['status']=='completed' and success['observed']['code_models']==['Baseline']
    assert failed['task_id']!=success['task_id']


def test_explicit_label_mapping_ignores_introductory_prose_and_sentence_period():
    assert label_names_from_text('마지막 프레임 라벨 사용. 0=정상, 1=병상 이탈, 2=배회, 3=낙상.')=={'0':'정상','1':'병상 이탈','2':'배회','3':'낙상'}
    assert label_names_from_text('정상과 병상 이탈 성능이 중요하다')=={}


def test_full_console_retains_section_headings_without_details_widgets(tmp_path,monkeypatch):
    from research_agent.local_progress import payload
    from research_agent import simple_yaml
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR',str(tmp_path/'runtime'))
    simple_yaml.dump({'competition':{'name':'example'}},tmp_path/'competitions/example/state.yaml')
    folder=tmp_path/'experiments/example/trial_001/internal';folder.mkdir(parents=True)
    record={'competition':'example','trial_id':'trial_001','status':'completed','tasks':[task('score',metric='mae',cv_score=1.2)]}
    (folder/'execution_observation.json').write_text(json.dumps(record))
    html=payload('example')['html']
    assert 'research-progress-log' in html and '[학습·평가]' in html and 'MAE' in html
    assert '<details' not in html and '<table' not in html
