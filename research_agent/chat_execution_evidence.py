"""Typed, bounded reads of trial-owned artifacts for experiment chat."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path
from .chat_question_context import read_object


def _item(root,path,payload,priority=120):
    return (path.relative_to(root).as_posix(),json.dumps(payload,ensure_ascii=False,allow_nan=False),priority)


def _attempt(folder,observation):
    attempt_id=observation.get('attempt_id')
    if isinstance(attempt_id,str) and re.fullmatch(r'[A-Za-z0-9_-]+',attempt_id):
        return folder/'internal/execution'/attempt_id
    return None


def _split_evidence(root,folder,context,observation):
    attempt=_attempt(folder,observation)
    if not attempt:return []
    path=attempt/'split_manifest.json';split=read_object(path)
    if not split:return []
    summary={key:split[key] for key in ('strategy','seed','ratio','fingerprint','n_train','n_holdout','group_key','time_key','group_check') if key in split}
    summary['ratio_note']='ratio is the configured target; actual ratio is computed from observed counts'
    for part in ('train','holdout'):
        if isinstance(split.get(part+'_groups'),list):summary[part+'_group_count']=len(set(split[part+'_groups']))
    assignment_path=attempt/'sample_assignments.csv'
    if assignment_path.is_file():
        try:
            with assignment_path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
            if rows and {'sample_id','split','group'} <= set(rows[0]):
                partitions={part:[row for row in rows if row['split']==part] for part in ('train','holdout')}
                train=partitions['train'];holdout=partitions['holdout']
                groups=[{row['group'] for row in part if row['group']} for part in (train,holdout)]
                ids=[{row['sample_id'] for row in part} for part in (train,holdout)]
                summary.update(n_train=len(train),n_holdout=len(holdout),
                    duplicate_sample_ids=len(rows)-len({row['sample_id'] for row in rows}),
                    train_holdout_sample_overlap=len(ids[0]&ids[1]),
                    actual_holdout_fraction=len(holdout)/len(rows))
                if all(row['group'] for row in rows):
                    summary.update(train_group_count=len(groups[0]),holdout_group_count=len(groups[1]),group_overlap=len(groups[0]&groups[1]))
                summary['assignment_source']=assignment_path.relative_to(root).as_posix()
        except (OSError,ValueError,KeyError):summary['assignment_verification']='unavailable'
    files=context.get('manifest',{}).get('files') or []
    if files and all('group' in item and 'split' in item for item in files):
        groups={part:{item['group'] for item in files if item['split']==part} for part in ('train','holdout')}
        summary['registered_group_overlap']=len(groups['train']&groups['holdout'])
        if all(re.sub(r'_C[1-4]$','',Path(item['path']).stem)==item['group'] for item in files):
            summary['grouping_rule']='Scenario filename stem without trailing _C1 to _C4; all camera views and windows of the same scenario share a partition.'
        summary['patient_independence']='Not established by scenario IDs; no patient-independent claim is supported.'
    return [_item(root,path,{'evidence_kind':'observed_split','trial_id':folder.name,'measurement_status':'recorded','split':summary})]


def _model_evidence(root,folder,observation):
    attempt=_attempt(folder,observation)
    path=attempt/'pipeline_summary.json' if attempt else folder/'internal/execution_observation.json'
    pipeline=read_object(path)
    framework=observation.get('framework') or {}
    fit=pipeline or framework.get('fit') or {}
    measurements={key:fit[key] for key in ('class_name','device','device_source','parameter_count','fit_seconds','inference_seconds','n_inference_samples') if key in fit}
    tasks=[]
    keys={'optimizer','loss_function','batch_size','learning_rate','weight_decay','candidate_weight_decays','epochs','epoch','loss','accuracy','dropout','embedding_width','attention_heads','encoder_layers','feedforward_width','checkpoint_selection','early_stopping','scheduler','precision','seed','actual_device','class_counts','class_weights','training_samples','training_group_count','preprocessing','coordinate_preprocessing','input_features','geometry_encoding','trial_change','geometry_validation_passed','outside_signal_preserved','downstream_roi_signal_check_passed','learned_features','added_model_channels','scope'}
    seen=set()
    for task in observation.get('tasks') or []:
        work=str(task.get('work_id') or '')
        if work=='sample_construction':continue
        if not re.search(r'train|preprocess|construction|configuration|coordinate|normaliz',work,re.I):continue
        values={key:value for key,value in (task.get('observed') or {}).items() if key in keys}
        if not values:continue
        signature=json.dumps(values,sort_keys=True,ensure_ascii=False)
        if signature in seen:continue
        seen.add(signature)
        tasks.append({'work_id':work,'status':task.get('status'),
                      'measurement_phase':'training' if (task.get('observed') or {}).get('role')=='training' else 'configuration_or_preprocessing',
                      'observed':values})
    if not measurements and not tasks:return []
    # Never let early construction/configuration messages evict the actual
    # epoch and optimizer observations from the running training loop.
    tasks.sort(key=lambda task:task['measurement_phase']!='training')
    return [_item(root,path,{'evidence_kind':'observed_execution','trial_id':folder.name,
        'execution_status':observation.get('status'),'model':measurements,'tasks':tasks[:6],
        'observation_source':(folder/'internal/execution_observation.json').relative_to(root).as_posix()})]


def _code_evidence(root,folder,topics,question):
    path=folder/'internal/code_snapshot/model.py'
    if not path.is_file():return []
    try:
        source=path.read_text(encoding='utf-8-sig');tree=ast.parse(source)
    except (OSError,SyntaxError):return []
    nodes=[]
    for node in tree.body:
        if not isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):continue
        name=node.name.casefold();rank=0
        if 'preprocessing' in topics and re.search(r'preprocess|transform|normaliz|roi|sequence|imput',name):rank+=5
        if 'model' in topics and (isinstance(node,ast.ClassDef) or name=='fit'):rank+=3
        if 'split' in topics and re.search(r'fit|preprocess',name):rank+=2
        if re.search(r'\broi\b',question,re.I) and 'roi' in name:rank+=5
        if rank:nodes.append((rank,node.lineno,node))
    nodes.sort(key=lambda item:(-item[0],item[1]))
    excerpts=[];remaining=2700
    for _,_,node in nodes[:4]:
        text=ast.get_source_segment(source,node) or ''
        limit=min(remaining,1100)
        if limit<200:break
        excerpts.append({'symbol':node.name,'line':node.lineno,'excerpt':text[:limit],'partial':len(text)>limit})
        remaining-=min(len(text),limit)
    if not excerpts:return []
    # A preprocessing excerpt alone can omit predict(), making a shared training/
    # inference transform appear unverified. Include compact, actual call sites.
    helpers={node.name for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
    flow=[]
    for function in tree.body:
        if not isinstance(function,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
        if not re.search(r'fit|train|predict|preprocess|transform|normaliz|sequence',function.name,re.I):continue
        for statement in ast.walk(function):
            if not isinstance(statement,(ast.Assign,ast.AnnAssign,ast.Return,ast.Expr)):continue
            calls=[node.func.id for node in ast.walk(statement) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in helpers and node.func.id!='_task']
            if not calls:continue
            flow.append({'caller':function.name,'line':statement.lineno,'code':ast.unparse(statement)[:220]})
    flow.sort(key=lambda row:(0 if row['caller'].startswith('predict') else 1 if row['caller']=='fit' else 2,row['line']))
    payload={'evidence_kind':'code_snapshot_excerpt','trial_id':folder.name,
        'authority':'Source code, not a measurement. Partial excerpts do not prove absent behavior.',
        'sha256':hashlib.sha256(source.encode()).hexdigest(),'call_flow':flow[:12],'symbols':excerpts}
    while len(json.dumps(payload,ensure_ascii=False))>3600 and payload['symbols']:payload['symbols'].pop()
    while len(json.dumps(payload,ensure_ascii=False))>3600 and payload['call_flow']:payload['call_flow'].pop()
    return [_item(root,path,payload,115)]


def direct_evidence(root,competition,question_context):
    if question_context['kind']=='general':return []
    topics=question_context['topics'];results=[]
    if 'status' in topics:
        loop_path=root/'demo_workspaces/_runtime/auto_loop_state.json'
        loop=read_object(loop_path)
        if loop.get('competition')==competition:
            fields=('competition','status','phase','current_trial','next_trial','last_completed_trial','updated_at','error')
            results.append(_item(root,loop_path,{'evidence_kind':'recorded_execution_state',
                'authority':'Current recorded loop state. Not proof a historical plan has executed.',
                'state':{key:loop[key] for key in fields if key in loop}}))
    for trial in question_context['target_trials']:
        folder=root/'experiments'/competition/trial
        context=read_object(folder/'internal/personal_runtime_context.json')
        observation=read_object(folder/'internal/execution_observation.json')
        if 'status' in topics:
            from .trial_artifacts import read_trial_json,trial_artifact_path
            for name in ('contract_coding_result.json','auto_loop_trial.json'):
                record=read_trial_json(folder,name)
                fields=('status','issues','blocking_issues','validation_issues','error','failed_stage','next_action')
                detail={key:record[key] for key in fields if key in record}
                if detail:results.append(_item(root,trial_artifact_path(folder,name),{'evidence_kind':'recorded_preparation_result','trial_id':trial,'result':detail}))
        if 'split' in topics:results.extend(_split_evidence(root,folder,context,observation))
        if any(topic in topics for topic in ('preprocessing','model','overview','status')):
            model_items=_model_evidence(root,folder,observation)
            if len(question_context['target_trials'])>2:
                model_items=[(source,json.dumps({key:value for key,value in json.loads(text).items() if key!='tasks'},ensure_ascii=False),priority) for source,text,priority in model_items]
            results.extend(model_items)
        if len(question_context['target_trials'])<=2 and any(topic in topics for topic in ('preprocessing','model','split')):
            results.extend(_code_evidence(root,folder,topics,question_context['question']))
        if any(topic in topics for topic in ('data','preprocessing')) and context.get('manifest'):
            manifest=context['manifest']
            payload={key:manifest[key] for key in ('layout','task_type','feature_columns','target_column','labels','window_size','step_size','input_contract','train_class_counts','validation_class_counts') if key in manifest}
            payload['source_file_count']=len(manifest.get('files') or [])
            results.append(_item(root,folder/'internal/personal_runtime_context.json',{'evidence_kind':'frozen_inputs','trial_id':trial,'inputs':payload},115))
        if 'plan' in topics:
            from .trial_artifacts import read_trial_json,trial_artifact_path
            plan=read_trial_json(folder,'demo_experiment_plan.json')
            if plan:
                fields=('status','plan_title','source_trial_id','primary_change_axis','candidate','keep_unchanged','change_details','success_criteria','input_requirements','issues')
                results.append(_item(root,trial_artifact_path(folder,'demo_experiment_plan.json'),{'evidence_kind':'plan_intent','trial_id':trial,'authority':'Intent only; not evidence of execution.','plan':{key:plan[key] for key in fields if key in plan}},120))
    return results
