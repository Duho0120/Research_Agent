"""Trial-owned execution evidence shared by planning and code-writing handoffs.

Code and plans remain separate from observed settings. Missing observations are
reported, never filled with parameters found in comments or an optimizer's
earlier construction step.
"""
import json
import math
import re

from .paths import experiment_dir, trial_dir
from .trial_artifacts import read_trial_json


INSTRUCTIONS = [
    'execution_evidence_history contains recorded execution settings and attempted changes; prefer training observations over initial configuration code or plan text.',
    'When a candidate depends on earlier executed values, declare execution_evidence_requirements: [{"kind":"executed_settings","trial_id":"trial_001","fields":["learning_rate"]}]. Use actual setting names from the supplied history.',
    'When avoiding repeated parameter values, also declare {"kind":"attempt_history","axis":"the exact primary change axis","fields":["learning_rate"]}. The framework will recover and check these records before code writing.',
    'Use nonempty fields only for dependencies on actual observed settings. For history of named methods/candidates without numerical dependencies use {"kind":"candidate_history","axis":"the exact primary change axis"}; this reports declared candidate identities and execution status, NOT proof that all proposed changes were implemented. Never emit attempt_history with empty fields.',
    'Settings from other stages may be addressed as preprocessing.blend_strength, or by their unambiguous observed field name. Do not require settings absent from the supplied history.',
    'Historical source inspection is performed by the framework from same-experiment saved snapshots. Declare source_code_requirements: [{"trial_id":"trial_001","symbols":["helper_name"]}] for mandatory historical code. Source configuration is NOT an executed measurement.',
    'The code writer has no interactive filesystem/shell tool. Review attached historical source now; implement prospective same-data checks inside the pipeline before full training. Do not require future runtime measurements before code can be written. change_verification.required_capabilities may contain historical_source_inspection and training_preflight only; unavailable prerequisites must block explicitly.',
    'Do not mark missing observations as supported. Explain the missing prerequisite or choose a candidate supported by available evidence; never invent an executed value from a plan or a default.',
]


def _read(path):
    try:
        data=json.loads(path.read_text(encoding='utf-8-sig'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):return {}


def _observed_values(observed):
    values={}
    for key,value in observed.items():
        if value is None:continue
        if isinstance(value,float) and not math.isfinite(value):continue
        if isinstance(value,(str,int,float,bool)):
            if not isinstance(value,str) or len(value)<=2000:values[key]=value
        elif isinstance(value,list) and len(value)<=32 and all(isinstance(v,(str,int,float,bool)) and not (isinstance(v,float) and not math.isfinite(v)) for v in value):
            values[key]=value
    return values


def requirement_issues(plan):
    """Shared, side-effect-free schema check for new and saved plans."""
    requirements = plan.get('execution_evidence_requirements', [])
    if not isinstance(requirements, list):
        return ['execution_evidence_requirements must be a list']
    issues = []
    for request in requirements:
        if not isinstance(request, dict) or set(request) - {'kind', 'trial_id', 'fields', 'axis'}:
            issues.append('Invalid execution evidence requirement')
            continue
        kind = request.get('kind')
        if kind not in {'executed_settings', 'attempt_history', 'candidate_history'}:
            issues.append('Unknown evidence requirement kind: ' + str(kind))
            continue
        fields = request.get('fields')
        if kind == 'candidate_history':
            if fields not in (None, []):
                issues.append('Candidate history does not resolve executed setting fields')
        elif not isinstance(fields, list) or not fields or any(
            not isinstance(field, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', field)
            for field in fields
        ):
            issues.append('Evidence fields must be explicit setting names')
        if kind in {'attempt_history', 'candidate_history'}:
            if not isinstance(request.get('axis'), str) or not request['axis'].strip():
                issues.append('Attempt history requires an explicit axis')
        elif not isinstance(request.get('trial_id'), str) or not re.fullmatch(r'trial_\d+', request['trial_id']):
            issues.append('Executed evidence requires an explicit trial_id')
    return list(dict.fromkeys(issues))


def _flatten_observed(values, prefix='', depth=0):
    result = {prefix + key: value for key, value in _observed_values(values).items()}
    if depth < 3:
        for key, value in values.items():
            if isinstance(value, dict) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', str(key)):
                result.update(_flatten_observed(value, prefix + str(key) + '.', depth + 1))
    return result


def _attach_stage_settings(record, tasks, source):
    """Expose measured stage values; ambiguous names require a qualified path."""
    choices = {}
    for index, task in enumerate(tasks):
        values = task.get('observed') or {}
        if not isinstance(values, dict) or task.get('status') != 'completed' or values.get('role') == 'training':
            continue
        # Older manual report_task events carry work_id, but no role/stage.
        # Preserve their identity without guessing a semantic role from a name.
        role = values.get('role') or task.get('stage') or task.get('work_id') or task.get('task_id')
        if not isinstance(role, str) or not role:
            role = 'task_' + str(index)
        settings = _flatten_observed(values)
        provenance = dict(task.get('_source', source))
        provenance.setdefault('pointer', f'/tasks/{index}/observed')
        if 'line' in task:
            provenance.pop('pointer', None)
            provenance['line'] = task['line']
        record['stage_settings'].append({'role': role, 'settings': settings, 'source': provenance})
        for field, value in settings.items():
            names = [field]
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', role):names.append(role + '.' + field)
            for name in names:
                choices.setdefault(name, []).append((value, provenance))
    for name, items in choices.items():
        if name not in record['settings'] and all(value == items[0][0] for value, _ in items):
            record['settings'][name] = items[0][0]
            record['setting_sources'][name] = items[0][1]


def _training_record(observation):
    choices=[]
    for index,task in enumerate(observation.get('tasks') or []):
        if not isinstance(task, dict):continue
        values=task.get('observed') or {}
        if not isinstance(values, dict):continue
        if values.get('role')!='training':continue
        epoch=values.get('epoch')
        if task.get('status')=='completed' or not isinstance(epoch,bool) and isinstance(epoch,(int,float)) and epoch>0:
            choices.append((task.get('start_sequence') or index,index,values))
    return max(choices,key=lambda item:(item[0],item[1])) if choices else None


def collect_trial(competition,trial):
    folder=trial_dir(competition,trial)
    path=folder/'internal/execution_observation.json'
    observation=_read(path);metrics=_read(folder/'metrics.json')
    plan=read_trial_json(folder,'demo_experiment_plan.json')
    record={'trial_id':trial,'execution_status':observation.get('status') or ('legacy_measured' if metrics else 'not_executed'),
            'primary_change_axis':plan.get('primary_change_axis') or metrics.get('change_axis'),
            'settings':{},'sources':[],'model':{},'stage_settings':[],'setting_sources':{},
            'attempt_id': observation.get('attempt_id'), 'candidate': plan.get('candidate'),
            'score':{}}
    measured_score = {key:metrics[key] for key in ('cv_score','metric','objective','attempt_id') if key in metrics}
    current = observation.get('attempt_id')
    score_attempt = metrics.get('attempt_id')
    # A successful latest attempt alone does not bind a pre-existing metrics
    # file to it: collection may have stopped before copying the new score.
    score_matches = (bool(score_attempt) and current == score_attempt if current else
                     not score_attempt and not observation)
    if measured_score and score_matches:
        record['score'] = measured_score
        record['score_binding'] = 'attempt_id' if current and score_attempt else 'legacy_unverified'
    elif measured_score:
        record['last_valid_result'] = {'score': measured_score, 'binding': 'different_or_unknown_attempt'}
    selected=_training_record(observation)
    if selected:
        _,index,values=selected
        record['settings']=_flatten_observed(values)
        record['sources'].append({'path':f'{trial}/internal/execution_observation.json','pointer':f'/tasks/{index}/observed','attempt_id':observation.get('attempt_id')})
    # Replay final updates from the durable journal, including fields omitted
    # by a compact snapshot. Never read another attempt or an arbitrary path.
    if observation.get('attempt_id'):
        events=folder/'internal/execution/events.jsonl'
        recovered={}
        try:
            with events.open(encoding='utf-8') as stream:
                for number,line in enumerate(stream,1):
                    try:event=json.loads(line)
                    except ValueError:continue
                    values=event.get('details') or {}
                    if event.get('attempt_id')!=observation['attempt_id'] or not isinstance(values,dict):continue
                    key=event.get('task_id') or event.get('stage')
                    previous=recovered.get(key,{})
                    if event.get('status')=='started' and previous.get('status') in {'completed','failed','stopped','cancelled'}:
                        previous={}
                    task=previous or {'observed':{},'status':'started','start_sequence':number}
                    recovered[key]=task
                    task['observed'].update(values);task['status']=event.get('status');task['line']=number
                    for identity in ('work_id','stage','source','task_name'):
                        if event.get(identity):task[identity]=event[identity]
        except OSError:pass
        recovery=_training_record({'tasks':list(recovered.values())})
        if recovery:
            _,index,values=recovery
            record['settings']=_flatten_observed(values)
            record['sources'] = [{'path':f'{trial}/internal/execution/events.jsonl','line':list(recovered.values())[index]['line'],'attempt_id':observation['attempt_id'],'recovered_from_journal':True}]
    for field in record['settings']:
        record['setting_sources'][field] = record['sources'][0]
    stage_tasks = [{**task, '_source':{
        'path':f'{trial}/internal/execution_observation.json','attempt_id':current,
        'pointer':f'/tasks/{index}/observed'}}
        for index, task in enumerate(observation.get('tasks') or []) if isinstance(task,dict)]
    if current:
        journal_tasks = [{**task, 'task_id': key, '_source': {
            'path':f'{trial}/internal/execution/events.jsonl','attempt_id':current}}
            for key, task in recovered.items()]
        journal_ids = set(recovered)
        stage_tasks = [task for task in stage_tasks if task.get('task_id') not in journal_ids] + journal_tasks
    _attach_stage_settings(record, stage_tasks,
                           {'path':f'{trial}/internal/execution_observation.json','attempt_id':current})
    fit=(observation.get('framework') or {}).get('fit') or {}
    record['model']={key:fit[key] for key in ('class_name','device','parameter_count') if key in fit}
    if record['model']:record['sources'].append({'path':f'{trial}/internal/execution_observation.json','pointer':'/framework/fit','attempt_id':observation.get('attempt_id')})
    record['training_attempted']=bool(record['settings'] or fit or 'fit' in (observation.get('stages') or {}) or metrics)
    record['evaluation_condition']=metrics.get('personal_comparison_id') if score_matches else None
    return record


def _field(name):
    return {'lr':'learning_rate','wd':'weight_decay','bs':'batch_size'}.get(name,name)


def build_evidence(competition,trial,plan,*,code_base=None,plan_text=''):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',competition) or not re.fullmatch(r'trial_\d+',trial):raise ValueError('Invalid experiment/trial identity')
    text=json.dumps(plan,ensure_ascii=False)+'\n'+plan_text
    required=plan.get('execution_evidence_requirements',[])
    schema_issues=requirement_issues(plan)
    issues=list(schema_issues)
    if not isinstance(required,list):required=[]
    requirements=list(required)
    symbols=re.findall(r'\bexecuted_([a-zA-Z][a-zA-Z0-9_]*?)_(trial_\d+)',text)
    for field,reference in symbols:
        request={'kind':'executed_settings','trial_id':reference,'fields':[_field(field)]}
        if request not in requirements:requirements.append(request)
    # Backward compatibility for already approved symbolic plans, including
    # formulas over arbitrary recorded fields, not just learning rates.
    if symbols and re.search(r'already.*attempt|attempt.*history|시도.*이력|이미.*시도',text,re.I):
        request={'kind':'attempt_history','axis':plan.get('primary_change_axis'),'fields':sorted({_field(field) for field,_ in symbols})}
        if request not in requirements:requirements.append(request)
    references={f'trial_{int(number):03}' for number in re.findall(r'trial_(\d+)',text)}
    if code_base:references.add(code_base)
    references.discard(trial)
    for request in requirements:
        if isinstance(request,dict) and request.get('trial_id'):references.add(str(request['trial_id']))
    directories=[p.name for p in experiment_dir(competition).glob('trial_*') if p.is_dir() and re.fullmatch(r'trial_\d+',p.name) and int(p.name[6:])<int(trial[6:])]
    records={name:collect_trial(competition,name) for name in sorted(set(directories)|{ref for ref in references if re.fullmatch(r'trial_\d+',ref) and int(ref[6:])<int(trial[6:])})}
    resolved=[]
    for request in requirements:
        if requirement_issues({'execution_evidence_requirements':[request]}):continue
        fields=request.get('fields') or []
        kind=request.get('kind');answer={'requirement':request,'status':'ready'}
        if kind=='executed_settings':
            reference=request.get('trial_id');record=records.get(reference,{})
            missing=[field for field in fields if _field(field) not in record.get('settings',{})]
            if record.get('execution_status')!='completed' or missing:
                issues.append(f'Executed evidence unavailable: {reference}: {", ".join(missing) or "completed execution"}')
                answer.update(status='missing',missing_fields=missing)
            else:answer['values']={field:record['settings'][_field(field)] for field in fields}
        elif kind in {'attempt_history', 'candidate_history'}:
            axis=request.get('axis')
            if not isinstance(axis,str) or not axis:issues.append('Attempt history requires an explicit axis');continue
            history=[record for record in records.values() if record.get('primary_change_axis')==axis and record['training_attempted']]
            if kind == 'candidate_history':
                answer.update(attempt_count=len(history), attempts=[{
                    'trial_id':record['trial_id'], 'attempt_id':record['attempt_id'],
                    'execution_status':record['execution_status'],
                    'declared_candidate':record['candidate'],
                    'candidate_authority':'saved_plan_not_execution_verification'} for record in history])
                resolved.append(answer)
                continue
            unknown=[{'trial_id':record['trial_id'],'fields':[field for field in fields if _field(field) not in record['settings']]} for record in history]
            unknown=[item for item in unknown if item['fields']]
            if unknown:issues.append('Attempted settings missing: '+json.dumps(unknown,ensure_ascii=False));answer['status']='missing'
            answer.update(attempt_count=len(history),unknown=unknown,attempts=[{'trial_id':record['trial_id'],'execution_status':record['execution_status'],'values':{field:record['settings'].get(_field(field)) for field in fields}} for record in history])
        else:issues.append('Unknown evidence requirement kind: '+str(kind));answer['status']='missing'
        resolved.append(answer)
    # Full provenance belongs to explicit references. Repeating a source
    # object for every field in every optional history row inflates prompts.
    history=[{**{key:record[key] for key in ('trial_id','attempt_id','execution_status','settings','model','score','candidate')},
              **({'last_valid_result':record['last_valid_result']} if 'last_valid_result' in record else {}),
              'axis':record['primary_change_axis']} for record in records.values() if record['training_attempted']]
    selected={ref:records.get(ref,{'trial_id':ref,'execution_status':'not_available','settings':{}}) for ref in sorted(references)}
    from .source_evidence import build_source_evidence
    source_evidence = build_source_evidence(competition, trial, plan, references=references, code_base=code_base)
    issues.extend(source_evidence['issues'])
    return {'schema_version':1,'status':'blocked' if issues else 'ready','competition':competition,'trial_id':trial,
            'code_base_trial_id':code_base,'references':selected,'requirements':resolved,'issues':issues,
            'source_evidence': source_evidence,
            'error_kind': 'invalid_requirements' if schema_issues else ('unsupported_prerequisites' if source_evidence['issues'] else ('missing_observations' if issues else None)),
            'next_action': 'revise-demo-plan' if schema_issues or source_evidence['issues'] else ('recover-recorded-execution-evidence' if issues else None),
            'attempt_history':history[-40:],'total_observed_attempts':len(history),'history_omitted_count':max(0,len(history)-40),
            'symbol_values':{f'executed_{field}_{ref}':records.get(ref,{}).get('settings',{}).get(_field(field)) for field,ref in symbols},
            'authority':'Training observations and durable execution events are actual settings. Source code, plan values, and construction defaults are not substitutes. Missing means unknown. Preserve evaluation conditions and unrelated settings.'}
