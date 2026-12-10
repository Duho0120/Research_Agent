"""Persist sequential requests using the existing insight journal/lifecycle."""
from copy import deepcopy
from . import paths
from .paths import competition_memory_dir
from .insight_requests import VERSION, extract_requests, is_environment_axis
from .insight_journal import transactional


def sequence_records(record, interpretation):
    requests=interpretation.get('requests') or [interpretation]
    result=[]
    for index,request in enumerate(requests,1):
        item=deepcopy(record)
        selected=request.get('request_text') or record['raw_text']
        item.update(interpretation={key:value for key,value in request.items() if key!='requests'},
                    axis=request['axis'],request_text=record['raw_text'] if len(requests)==1 else selected,
                    request_parser_version=VERSION,request_index=index,request_count=len(requests))
        item['insight_context']={'version':1,'original_text':record['raw_text'],'selected_request':selected,
                                'deferred_requests':[{'axis':other['axis'],'request_text':other.get('request_text','')} for position,other in enumerate(requests,1) if position>index]}
        if len(requests)>1:
            item.update(batch_id=record['insight_id'],scope='sequential_trial',
                        insight_id=record['insight_id'] if index==1 else record['insight_id']+f'.r{index}',
                        status='pending' if index==1 else 'queued',
                        target_trial=record['target_trial'] if index==1 else None,
                        waiting_for=None if index==1 else result[-1]['insight_id'],
                        original_source_trial_id=record['source_trial_id'])
        result.append(item)
    return result


@transactional
def activate_next_request(competition,source_trial,next_trial):
    from .user_insight_policy import _read_jsonl,_write_jsonl,_load_json,_next_trial_id,insight_is_pending
    if _next_trial_id(source_trial)!=next_trial:return None
    path=competition_memory_dir(competition)/'user_insights.jsonl'
    rows=_read_jsonl(path)
    active=next((row for row in reversed(rows) if row.get('scope')=='sequential_trial' and row.get('target_trial')==next_trial and insight_is_pending(row)),None)
    if active:return active
    for row in rows:
        if row.get('status')!='queued':continue
        previous=next((item for item in rows if item['insight_id']==row.get('waiting_for')),None)
        if not previous or previous.get('target_trial')!=source_trial:continue
        folder=paths.trial_dir(competition,source_trial)
        cycle=_load_json(folder/'workspace_result_cycle.json') or _load_json(folder/'internal/workspace_result_cycle.json')
        evaluated=cycle.get('status') in {'completed','already_processed','completed_review_deferred'}
        check=previous.get('application_check') or {}
        if not evaluated or check.get('applied') is not True or check.get('trial_id')!=source_trial:
            return {'status':'blocked','reason':'queued_insight_waiting_for_verified_evaluation',
                    'waiting_for_trial':source_trial,'next_trial_id':next_trial,'insight_id':row['insight_id']}
        row.update(status='pending',source_trial_id=source_trial,target_trial=next_trial)
        _write_jsonl(path,rows)
        return row
    return None


@transactional
def upgrade_pending_request(competition,record):
    """Reinterpret only an unexecuted request; completed trials stay immutable."""
    from .user_insight_policy import _read_jsonl,_write_jsonl,insight_is_pending,insight_target_trial,interpret_user_insight
    path=competition_memory_dir(competition)/'user_insights.jsonl'
    rows=_read_jsonl(path)
    record=next((row for row in rows if row['insight_id']==record['insight_id']),record)
    if record.get('request_parser_version')==VERSION or not insight_is_pending(record):return record
    requests=extract_requests(record.get('raw_text') or '')
    if not any(is_environment_axis(item['axis']) for item in requests) and len(requests)<2:return record
    folder=paths.trial_dir(competition,str(insight_target_trial(record)))
    # A failed/running attempt also has a frozen interpretation: do not retarget it.
    if any((folder/name).exists() for name in ['metrics.json','internal/execution_observation.json','internal/personal_runtime_context.json']):return record
    updated=deepcopy(record)
    updated['interpretation_history']=list(record.get('interpretation_history') or [])+[{'axis':record.get('axis'),'interpretation':record.get('interpretation'),'reason':'explicit_request_parser_v2'}]
    updated['status']='pending'
    additions=sequence_records(updated,interpret_user_insight(record['raw_text']))
    index=next(i for i,item in enumerate(rows) if item['insight_id']==record['insight_id'])
    rows[index:index+1]=additions;_write_jsonl(path,rows)
    return additions[0]


def local_or_sequence_base(competition,source_trial,record,decision_context,fallback):
    from .execution_profile import load_execution_profile,is_personal_profile
    try:personal=is_personal_profile(load_execution_profile(competition))
    except (OSError,ValueError):personal=False
    if personal or record.get('scope')=='sequential_trial':
        # recommended_base_trial can be a regressed candidate retained for
        # same-axis refinement. A *different* queued axis starts from the
        # accepted/global best instead of inheriting that refinement candidate.
        base=(decision_context.get('best_decision_card') or {}).get('trial_id') or decision_context.get('recommended_base_trial')
        if base and paths.trial_dir(competition,str(base)).joinpath('metrics.json').is_file():
            from .user_insight_policy import _load_json,_insight_for_target_trial
            previous=_insight_for_target_trial(competition,source_trial)
            source=_load_json(paths.trial_dir(competition,source_trial)/'metrics.json')
            baseline=_load_json(paths.trial_dir(competition,str(base))/'metrics.json')
            # A verified environment transition with identical quality is
            # useful progress even though it need not increase the ML score.
            if previous and is_environment_axis(previous.get('axis')) and (previous.get('application_check') or {}).get('applied') and source.get('cv_score') is not None and source.get('cv_score')==baseline.get('cv_score') and source.get('metric')==baseline.get('metric') and source.get('personal_comparison_id')==baseline.get('personal_comparison_id'):
                return source_trial
            return str(base)
        # Latest completed source is safe if no accepted-base evidence exists.
        if personal:return source_trial
    return fallback


def queued_requests(competition):
    from .user_insight_policy import _read_jsonl
    return [row for row in _read_jsonl(competition_memory_dir(competition)/'user_insights.jsonl') if row.get('status')=='queued']


def environment_plan_issues(competition,trial,plan):
    from .user_insight_policy import _insight_for_target_trial
    row=_insight_for_target_trial(competition,trial)
    requested=bool(row and is_environment_axis(row.get('axis')))
    selected=is_environment_axis(plan.get('primary_change_axis'))
    if selected and not requested:return ['execution_environment_requires_researcher_insight']
    if requested and not selected:return ['researcher_execution_environment_request_missing_from_plan']
    if requested:
        target=(row.get('interpretation') or {}).get('execution_request') or {}
        if target.get('target')=='unspecified' or not target.get('researcher_requested'):
            return ['execution_environment_target_requires_clarification']
    return []
