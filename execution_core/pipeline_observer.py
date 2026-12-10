"""AST-bound pipeline observation. Original workspace files are never rewritten.

Only the fit/load_samples pipeline is instrumented, outside tensor/batch inner
loops. Labels describe located operations; status/values come from execution.
"""
from __future__ import annotations
import ast
from contextlib import contextmanager
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

from .observation import atomic_json, report_task
from .progress_metadata import clean_label_names


def calls(node):
    return {n.func.id if isinstance(n.func,ast.Name) else n.func.attr
            for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))}


def targets(node):
    values=node.targets if isinstance(node,ast.Assign) else [node.target] if isinstance(node,(ast.AnnAssign,ast.AugAssign)) else []
    return {n.id for value in values for n in ast.walk(value) if isinstance(n,ast.Name)}


def safe_value(value):
    if type(value) in {int,float,str,bool,type(None)}:return value if not isinstance(value,str) else value[:160]
    if type(value) in {list,tuple} and len(value)<=64:
        result=[safe_value(item) for item in value]
        return result if all(item is not None for item in result) else None
    module=type(value).__module__.split('.')[0]
    if module in {'numpy','torch'}:
        try:
            size=int(value.numel()) if module=='torch' else int(value.size)
            if size<=64:
                return value.detach().cpu().tolist() if module=='torch' else value.tolist()
        except (AttributeError,TypeError,ValueError):pass
    return None


def measured(frame, spec, context=None):
    local=frame.f_locals; output={'role':spec['role']}
    for key in ('class_counts','class_weights'):
        if key in local and (spec['role'] in {'distribution','weights'}):
            value=safe_value(local[key])
            if value is not None:
                names=clean_label_names((context or {}).get('class_label_names'))
                if isinstance(value,list) and names:value={names.get(str(i),str(i)):count for i,count in enumerate(value)}
                output[key]=value
    if spec['role']=='training':
        output['role']='training'
        model=local.get(spec.get('model_var','model'))
        if model is not None:output['model_name']=type(model).__name__
        if local.get('device') is not None:output['device']=str(local['device'])
        if spec.get('epochs') is not None:output['epochs']=spec['epochs']
        history=local.get('history')
        if type(history)==list and history and type(history[-1])==dict:
            for key in ('epoch','epochs','loss','accuracy'):
                value=safe_value(history[-1].get(key))
                if value is not None:output[key]=value
    if spec['role'] in {'sequence','csv','sort','integrity'}:
        manifest=local.get('manifest')
        if type(manifest)==dict and spec['role']=='sequence':
            for source,key in [('feature_columns','input_features'),('window_size','window_size'),('step_size','stride')]:
                value=safe_value(manifest.get(source))
                if value is not None:output[key]=value
        if spec['role']=='sequence':
            if type(local.get('window'))==int:output['window_size']=local['window']
            if type(local.get('samples'))==list:output['n_samples']=len(local['samples'])
        # rows is the current file, samples is an unrelated running accumulator.
        # Never attach the latter (e.g. 8625 before the last append) to CSV/sort.
        if type(local.get('rows'))==list and spec['role'] in {'csv','sort'}:
            output['current_file_rows']=len(local['rows'])
    if spec['role']=='batch':
        loader=local.get('loader')
        if type(loader).__module__.startswith('torch.utils.data'):
            output['batch_size']=loader.batch_size
    if spec['role'] in {'sequence','preprocess'}:
        for key in ('raw','x'):
            value=local.get(key)
            if type(value).__module__.split('.')[0] in {'numpy','torch'}:
                output['input_shape' if key=='raw' else 'output_shape']=[int(item) for item in value.shape]
    if spec['role']=='optimizer':
        optimizer=local.get('optimizer')
        if type(optimizer).__module__.startswith('torch.optim') and optimizer.param_groups:
            output['optimizer']=type(optimizer).__name__
            for key in ('lr','weight_decay'):
                if key in optimizer.param_groups[0]:output[key]=optimizer.param_groups[0][key]
    if spec['role']=='loss' and local.get('criterion') is not None:
        output['loss_function']=type(local['criterion']).__name__
    return output


class Reporter:
    def __init__(self,context=None):self.stack=[];self.context=context or {}

    @contextmanager
    def scope(self, module):
        state={'module':module,'aggregate':{},'failed':None}
        self.stack.append(state)
        try:yield
        except BaseException as error:
            state['error']=str(error)
            raise
        finally:
            for key,entry in state['aggregate'].items():
                if key==state['failed']:continue
                status='interrupted' if state.get('error') else 'completed'
                values=dict(entry['values'])
                if state.get('error'):values['error']=state['error']
                report_task(key,entry['name'],status,**values)
            self.stack.pop()

    @contextmanager
    def task(self, spec):
        frame=sys._getframe(2)  # caller of contextlib.__enter__, the original function
        key=spec['id']; state=self.stack[-1]
        values=measured(frame,spec,self.context)
        if spec['aggregate']:
            if key not in state['aggregate']:
                state['aggregate'][key]={'name':spec['name'],'values':{}}
                report_task(key,spec['name'],'started',**values)
        else:report_task(key,spec['name'],'started',**values)
        try:yield
        except BaseException as error:
            state['failed']=key
            report_task(key,spec['name'],'failed',error=str(error))
            raise
        else:
            values=measured(frame,spec,self.context)
            if spec['aggregate']:
                entry=state['aggregate'][key]
                current_rows=values.pop('current_file_rows',None)
                if current_rows is not None:
                    entry['values']['rows_processed']=entry['values'].get('rows_processed',0)+current_rows
                entry['values'].update(values)
                entry['values']['operations_processed']=entry['values'].get('operations_processed',0)+1
                if spec['role'] in {'csv','sort'}:entry['values']['measurement_scope']='file_operations_total'
                report_task(key,spec['name'],'running',**entry['values'])
            else:report_task(key,spec['name'],'completed',**values)


class Transformer(ast.NodeTransformer):
    def __init__(self, module, source):
        self.module=module;self.source=source;self.plan=[];self.function=None;self.covered=[]
        root=ast.parse(source)
        self.functions={n.name:n for n in root.body if isinstance(n,ast.FunctionDef)}
        self.classes={n.name for n in root.body if isinstance(n,ast.ClassDef)}
        self.explicit=set()
        for node in ast.walk(root):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='report_task' and node.args and isinstance(node.args[0],ast.Constant):self.explicit.add(node.args[0].value)

    def describe(self,node):
        if self.function=='fit' and any(start<=node.lineno and node.end_lineno<=end for start,end in self.covered):return None
        invoked=calls(node); assigned=targets(node); text=ast.unparse(node)
        role=None;name=None;epochs=None;model_var='model'
        if self.function=='load_samples':
            if isinstance(node,ast.If) and {'sha256','hexdigest'}<=invoked and 'csv_integrity' not in self.explicit:
                role,name='integrity','CSV 무결성 확인'
            elif isinstance(node,ast.With) and 'DictReader' in invoked:role,name='csv','CSV 데이터 읽기'
            elif isinstance(node,ast.Expr) and 'sort' in invoked:role,name='sort','프레임 순서 정렬' if 'frame_idx' in text else '데이터 순서 정렬'
            elif isinstance(node,ast.For) and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Name) and node.iter.func.id=='range' and 'append' in invoked and 'sample_construction' not in self.explicit:
                role,name='sequence','시계열 시퀀스 구성' if 'sequence' in text else '표 데이터 샘플 구성'
        else:
            if isinstance(node,ast.For) and {'backward','step'}<=invoked:
                role,name='training','모델 학습'
                if isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Name) and node.iter.func.id=='range' and len(node.iter.args)==1 and isinstance(node.iter.args[0],ast.Constant) and type(node.iter.args[0].value)==int:epochs=node.iter.args[0].value
            elif isinstance(node,(ast.Expr,ast.Assign)) and invoked & {'fit','fit_transform','transform'}:
                direct=[call for call in ast.walk(node) if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr in {'fit','fit_transform','transform'}]
                if direct:
                    training=direct[0].func.attr=='fit'
                    role,name=('training','모델 학습') if training else ('preprocess','전처리 적합·적용' if direct[0].func.attr=='fit_transform' else '전처리 적용')
                    if isinstance(direct[0].func.value,ast.Name):model_var=direct[0].func.value.id
            elif 'class_counts' in assigned and 'bincount' in invoked:role,name='distribution','학습 클래스 분포 확인'
            elif 'class_weights' in assigned and not isinstance(node,ast.AugAssign):
                role,name='weights','손실 가중치 계산'
                for expr in ast.walk(node):
                    if isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Pow) and ast.unparse(expr.right) in {'-0.5','-(1 / 2)'} and any(isinstance(item,ast.Name) and item.id=='class_counts' for item in ast.walk(expr.left)):name='제곱근 역빈도 손실 가중치 계산'
            elif invoked & self.classes:
                if 'optimizer' in assigned:role,name='optimizer','최적화기 구성'
                elif 'criterion' in assigned:role,name='loss','손실 함수 구성'
                else:
                    is_model=bool(assigned & {'model','classifier','estimator','clf','regressor'})
                    role,name=('model' if is_model else 'component'),next(iter(sorted(invoked & self.classes)))+(' 모델 구성' if is_model else ' 구성')
            elif 'optimizer' in assigned:role,name='optimizer','최적화기 구성'
            elif 'criterion' in assigned:role,name='loss','손실 함수 구성'
            elif 'DataLoader' in invoked:role,name='batch','학습 배치 구성'
            elif 'predict_batch' in invoked and 'fixture' in assigned:role,name='prediction_check','학습 샘플 대상 예측 형식 점검'
            elif isinstance(node,ast.Assign):
                for called in sorted(invoked & self.functions.keys()):
                    helper=self.functions[called]; operations=calls(helper)
                    if 'report_task' in operations:continue
                    if {'mean','std'}<=operations:
                        fields={key.value for item in ast.walk(helper) if isinstance(item,ast.Dict) for key in item.keys if isinstance(key,ast.Constant)}
                        role,name='preprocess',('학습 구간의 결측치·표준화 통계 계산' if 'nanmedian' in operations else '학습 구간의 표준화 통계 계산') if {'means','scales'}<=fields else '학습 데이터 평균·표준편차 계산'
                    elif 'where' in operations and 'isfinite' in operations and any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div) for n in ast.walk(helper)):
                        centered=any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Sub) for n in ast.walk(helper))
                        role,name='preprocess','입력 결측치 보정·표준화 적용' if centered and 'means' in ast.unparse(helper) and 'scales' in ast.unparse(helper) else '입력 결측치 보정·스케일 변환'
                    elif 'stack' in operations and 'sequence' in ast.unparse(helper):role,name='sequence','입력 시퀀스 배열 구성'
                    else:
                        doc=ast.get_docstring(helper)
                        role,name='custom',(doc.strip().splitlines()[0][:100] if doc else called+' 처리')
                    break
        if not role:return None
        return {'id':f'auto:{self.module}:{self.function}:{node.lineno}','name':name,'role':role,'epochs':epochs,
                'aggregate':self.function=='load_samples','model_var':model_var,'line':node.lineno,'end_line':node.end_lineno}

    def wrap(self,statements,spec):
        self.plan.append(spec)
        context=ast.Call(ast.Attribute(ast.Name('__ra_progress_observer__',ast.Load()),'task',ast.Load()),[ast.parse(repr(spec),mode='eval').body],[])
        return ast.copy_location(ast.With([ast.withitem(context,None)],statements),statements[0])

    def block(self,body):
        output=[];index=0
        while index<len(body):
            node=body[index];spec=self.describe(node)
            if spec:
                end=index+1
                if spec['role'] in {'weights','prediction_check'}:
                    while end<len(body):
                        next_node=body[end]
                        next_spec=self.describe(next_node)
                        if spec['role']=='weights' and next_spec and next_spec['role']!='weights':break
                        if isinstance(next_node,(ast.Return,ast.For)) or (isinstance(next_node,ast.Assign) and (targets(next_node)&{'model','optimizer','criterion','loader'})):break
                        if '_log' in calls(next_node) and 'pipeline_summary' in ast.unparse(next_node):break
                        if spec['role']=='prediction_check' and 'prediction_format_check' in ast.unparse(next_node):end+=1;break
                        end+=1
                spec['end_line']=body[end-1].end_lineno
                output.append(self.wrap(body[index:end],spec));index=end
            else:
                # Recurse only through pipeline control flow, never tensor inner loops.
                if self.function=='load_samples' and isinstance(node,(ast.For,ast.If)):
                    node.body=self.block(node.body)
                    if node.orelse:node.orelse=self.block(node.orelse)
                output.append(node);index+=1
        return output

    def visit_FunctionDef(self,node):
        if node.name not in {'fit','load_samples'}:return node
        # Reuse explicit, bounded event spans while filling uncovered operations.
        self.covered=[];opened={}
        if node.name=='fit':
            events=sorted((event for event in ast.walk(node) if isinstance(event,ast.Call) and isinstance(event.func,ast.Name) and event.func.id=='report_task' and len(event.args)>=3 and all(isinstance(event.args[i],ast.Constant) for i in (0,2))),key=lambda event:event.lineno)
            for event in events:
                key,status=event.args[0].value,event.args[2].value
                if status=='started':opened[key]=event.lineno
                elif status in {'completed','failed','interrupted'} and key in opened:self.covered.append((opened.pop(key),event.end_lineno))
        self.function=node.name;body=self.block(node.body)
        if self.plan:
            context=ast.Call(ast.Attribute(ast.Name('__ra_progress_observer__',ast.Load()),'scope',ast.Load()),[ast.Constant(self.module)],[])
            doc=body[:1] if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str) else []
            node.body=doc+[ast.copy_location(ast.With([ast.withitem(context,None)],body[len(doc):]),node)]
        return node


class InstrumentLoader(importlib.abc.Loader):
    def __init__(self,path,module,directory,context):self.path=path;self.module=module;self.directory=directory;self.context=context
    def create_module(self,spec):return None
    def exec_module(self,module):
        source=self.path.read_text(encoding='utf-8-sig'); transformer=Transformer(self.module,source)
        tree=transformer.visit(ast.parse(source,filename=str(self.path)))
        ast.fix_missing_locations(tree)
        report={'source_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),'module':self.module,'tasks':transformer.plan,'mode':'in_memory_ast'}
        atomic_json(self.directory/f'progress_map_{self.module}.json',report)
        module.__dict__['__ra_progress_observer__']=Reporter(self.context)
        exec(compile(tree,str(self.path),'exec'),module.__dict__)


class InstrumentFinder(importlib.abc.MetaPathFinder):
    def __init__(self,modules,directory,context):self.modules=modules;self.directory=Path(directory);self.context=context
    def find_spec(self,fullname,path=None,target=None):
        if fullname not in self.modules:return None
        source=Path.cwd()/(fullname+'.py')
        if not source.is_file():return None
        return importlib.util.spec_from_file_location(fullname,source,loader=InstrumentLoader(source,fullname,self.directory,self.context))


def install(modules,directory,context=None):
    if directory:sys.meta_path.insert(0,InstrumentFinder(set(modules),directory,context or {}))
