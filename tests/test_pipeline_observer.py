import ast
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

from execution_core.pipeline_observer import Transformer,Reporter
from execution_core.orchestrator import run_trial


MODEL='''import numpy as np
import json
class ToyModel:
    def __init__(self): self.w=0.0;self.grad=0.0
class Optimizer:
    def __init__(self,model):self.model=model
    def step(self):self.model.w-=0.01*self.model.grad
class Loss:
    def __init__(self,model,x,y):
        self.value=float(np.mean((model.w*x-y)**2));self.grad=float(np.mean(2*(model.w*x-y)*x));self.model=model
    def backward(self):self.model.grad=self.grad
def _fit_preprocessing(raw):
    means=np.mean(raw,axis=0);scales=np.std(raw,axis=0)
    return {'means':means,'scales':np.where(scales>0,scales,1)}
def _transform(raw,stats):return np.where(np.isfinite(raw),raw,stats['means'])/stats['scales']
def fit(samples):
    raw=np.array([s['x'] for s in samples],dtype=float)
    y=np.array([s['label'] for s in samples],dtype=int)
    stats=_fit_preprocessing(raw)
    x=_transform(raw,stats)
    class_counts=np.bincount(y,minlength=2)
    class_weights=(class_counts+1).astype(float)**(-0.5)
    class_weights/=class_weights.mean()
    model=ToyModel()
    optimizer=Optimizer(model)
    history=[]
    for epoch in range(4):
        loss=Loss(model,x,y);loss.backward();optimizer.step()
        record={'epoch':epoch+1,'epochs':4,'loss':loss.value,'accuracy':float(np.mean((model.w*x>0.5)==y))}
        history.append(record)
        print(json.dumps({'event':'training_progress',**record}),flush=True)
    model.scale=float(stats['scales'])
    return model
def predict(fitted,sample):return {'label':fitted.w*sample['x']/fitted.scale}
'''


def compile_instrumented(source):
    transform=Transformer('model',source)
    tree=transform.visit(ast.parse(source));ast.fix_missing_locations(tree)
    namespace={'__ra_progress_observer__':Reporter()}
    exec(compile(tree,'model.py','exec'),namespace)
    return namespace,transform.plan


def test_automatic_pipeline_steps_preserve_numerical_result_without_log_calls():
    baseline={};exec(MODEL,baseline)
    samples=[{'x':float(i),'label':i%2} for i in range(20)]
    expected=baseline['fit'](samples)
    namespace,plan=compile_instrumented(MODEL);events=[]
    with patch('execution_core.pipeline_observer.report_task',side_effect=lambda key,name,status,**values:events.append((key,name,status,values))):
        actual=namespace['fit'](samples)
    assert actual.w==expected.w and actual.scale==expected.scale
    labels=[event[1] for event in events if event[2]=='completed']
    assert '학습' in ' '.join(labels)
    assert any('표준화 통계' in name for name in labels)
    assert any('보정·스케일 변환' in name for name in labels)
    assert '학습 클래스 분포 확인' in labels and '제곱근 역빈도 손실 가중치 계산' in labels
    training=next(event for event in events if event[2]=='completed' and event[3].get('role')=='training')
    assert training[3]['epoch']==4 and training[3]['loss']>=0
    distribution=next(event for event in events if event[2]=='completed' and event[3].get('role')=='distribution')
    assert distribution[3]['class_counts']==[10,10]
    assert all(spec['line']<=spec['end_line'] for spec in plan)


def test_unreached_operations_are_not_reported_and_failure_does_not_claim_completion():
    source='''def preprocess(x):
    """사용자 전처리"""
    raise ValueError('synthetic preprocess failure')
def fit(samples):
    if False:
        hidden=preprocess(samples)
    processed=preprocess(samples)
    return processed
'''
    namespace,_=compile_instrumented(source);events=[]
    with patch('execution_core.pipeline_observer.report_task',side_effect=lambda key,name,status,**values:events.append((key,name,status,values))):
        try:namespace['fit']([1])
        except ValueError as error:assert str(error)=='synthetic preprocess failure'
    assert len(events)==2 and events[0][2]=='started' and events[1][2]=='failed'
    assert events[0][0].endswith(':7')


def test_real_child_automatically_reports_existing_code_without_modifying_files(tmp_path,monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    (tmp_path/'model.py').write_text(MODEL,encoding='utf-8')
    (tmp_path/'data_loader.py').write_text('''def label_keys():return ['label']
def load_samples(data_dir,split):return [{'id':str(i),'x':float(i),'label':i%2} for i in range(24)]
''',encoding='utf-8')
    original={name:(tmp_path/name).read_bytes() for name in ['model.py','data_loader.py']}
    baseline=run_trial(tmp_path,sys.executable,data_dir=tmp_path,metric='mae',write_submission_artifact=False)
    observed=run_trial(tmp_path,sys.executable,data_dir=tmp_path,metric='mae',write_submission_artifact=False,trial_directory=tmp_path/'trial_001',competition='demo',trial_id='trial_001')
    assert baseline['status']==observed['status']=='completed',(baseline,observed)
    assert baseline['cv_score']==observed['cv_score']
    assert all((tmp_path/name).read_bytes()==value for name,value in original.items())
    record=json.loads(Path(observed['observation']['summary_path']).read_text(encoding='utf-8'))
    assert any('제곱근 역빈도' in task['name'] for task in record['tasks'])
    task=next(task for task in record['tasks'] if task['observed'].get('role')=='training')
    assert task['status']=='completed' and task['observed']['epoch']==4
    audit=json.loads((Path(record['attempt_directory'])/'progress_map_model.json').read_text(encoding='utf-8'))
    assert audit['mode']=='in_memory_ast' and len(audit['source_sha256'])==64


def test_legacy_loader_analysis_finds_real_operations_instead_of_outer_file_loop():
    source=Path('research_agent/personal_data_loader.py').read_text(encoding='utf-8')
    transform=Transformer('data_loader',source);tree=transform.visit(ast.parse(source))
    assert any(spec['role']=='sort' for spec in transform.plan)
    assert any(spec['role']=='csv' for spec in transform.plan)
    # Existing explicit integrity/sequence reports are reused, not duplicated.
    assert not any(spec['role']=='integrity' for spec in transform.plan)
