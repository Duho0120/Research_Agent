"""Question-focused literature context. Full records stay local and immutable."""
import ast
import json
import math
import re
from . import simple_yaml
from .paths import competition_dir,experiment_dir
from .cli_app import load_json
from .paper_review_bridge import _fingerprint
from .trial_artifacts import read_trial_json

CONTEXT_VERSION=2
CONTEXT_BYTES=10000


def encoded_size(value):
    return len(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode('utf-8'))


def terms(value):
    text=re.sub(r'([a-z])([A-Z])',r'\1 \2',str(value)).lower()
    stop={'연구','방법','대한','위해','현재','실험','관련','데이터','결과','모델','성능','찾고','싶어','우리','있어','이에','유의해서','검토해줘','training','model','data','research','method','results','performance','current','baseline','learning','features','recorded','false','true','none','null','input','using','with','from','that','this','have','only','sample','samples'}
    return {word for word in re.findall(r'[a-z][a-z0-9_-]{2,}|[가-힣]{2,}',text) if word not in stop}


def relevance(query,text):
    matches=sorted(terms(query)&terms(text))
    return {'accepted':len(matches)>=2,'matches':matches,'rule':'two distinct non-generic lexical terms; not semantic verification'}


def _actual(folder,metrics):
    facts=read_trial_json(folder,'executed_trial_facts.json')
    observation=load_json(folder/'internal/execution_observation.json')
    bound=observation.get('status')=='completed' and metrics.get('attempt_id')==observation.get('attempt_id') and bool(metrics.get('attempt_id'))
    result={'verification':'attempt_bound_execution' if bound else 'saved_records_not_independently_verified',
            'model':facts.get('model') or {},'split':metrics.get('split') or {},'observed_settings':{}}
    if not bound:
        result['model']={}
        result['recorded_metrics_metadata']={k:metrics[k] for k in ('model_type','model_params','feature_columns','training_procedure') if metrics.get(k) is not None and encoded_size(metrics[k])<=650}
        result['metadata_verification']='saved metrics metadata; not a verified execution-attempt binding'
    else:
        for task in observation.get('tasks',[]):
            values=task.get('observed') or {}
            for key in ('model_name','input_features','window_size','stride','feature_count','preprocessing','input_shape','actual_device','epochs','batch_size','optimizer','loss_function'):
                if key in values and encoded_size(values[key])<=650:
                    result['observed_settings'][key]=values[key]
    source=folder/'internal/code_snapshot/model.py'
    if not result['model'] and source.is_file():
        try:
            result['source_model_classes']=[n.name for n in ast.walk(ast.parse(source.read_text(encoding='utf-8-sig'))) if isinstance(n,ast.ClassDef)][:8]
            result['source_verification']='saved_source_only_not_runtime_measurement'
        except (OSError,SyntaxError):pass
    result['reference']=folder.name+'/internal/executed_trial_facts.json'
    return result


def build(experiment,direction='',*,parent_id=None):
    from .paper_request_editor import target_trial
    from .personal_experiment import settings_for_planner
    from . import paper_proposal
    state=simple_yaml.load(competition_dir(experiment)/'state.yaml')
    context=settings_for_planner(experiment,target_trial(experiment)) or {}
    settings=context.get('settings') or {}
    history=[];candidates=[];identities=[]
    # Select the best from ALL comparable completed records, before limiting history.
    for folder in sorted(experiment_dir(experiment).glob('trial_*')):
        if not folder.name[6:].isdigit():continue
        metrics=load_json(folder/'metrics.json')
        decision=read_trial_json(folder,'decision_card.json')
        run=read_trial_json(folder,'workspace_run.json')
        row={'trial':folder.name,'score':metrics.get('cv_score'),'metric':metrics.get('metric'),
             'axis':decision.get('active_axis') or metrics.get('change_axis'),
             'status':run.get('status'),'failure':run.get('failure')}
        history.append(row)
        identities.append(_fingerprint({'trial':folder.name,'metrics':metrics,'decision':decision,'run_status':run.get('status'),'failure':run.get('failure')}))
        if metrics:
            try:paper_proposal._live(experiment,folder.name)
            except (ValueError,OSError,KeyError,TypeError):continue
            score=metrics.get('cv_score')
            if isinstance(score,(int,float)) and not isinstance(score,bool) and math.isfinite(score):candidates.append((folder.name,metrics))
    if not candidates:raise ValueError('논문 검색을 실험에 연결하려면 로컬 평가가 완료된 기준 회차가 필요합니다. 초안은 보존됩니다.')
    from .personal_trial_context import same_evaluation_conditions
    latest_id,latest=candidates[-1]
    comparable=[item for item in candidates if item[0]==latest_id or same_evaluation_conditions(experiment,latest_id,latest,item[0],item[1])]
    baseline,metrics=sorted(comparable,key=lambda x:x[1]['cv_score'],reverse=latest.get('objective')!='minimize')[0]
    goal=settings.get('goal') or state['competition'].get('topic') or state.get('strategy',{}).get('current_focus') or '현재 실험 개선'
    metric_name={'macro_f1':'Macro-F1','accuracy':'정확도','rmse':'RMSE','mae':'MAE','r2':'R²'}.get(metrics.get('metric'),metrics.get('metric'))
    direction_name='낮을수록 좋음' if metrics.get('objective')=='minimize' else '높을수록 좋음'
    success=settings.get('success_criteria') or f'{metric_name} ({direction_name})'
    suggested=f'{str(goal)[:180]} · {str(success)[:180]}. 기존 실험과 실패를 참고해 다음 개선 방법을 조사합니다.'
    question=str(direction or '').strip() or suggested
    actual=_actual(experiment_dir(experiment)/baseline,metrics)
    core={k:settings[k] for k in ('goal','success_criteria','task_type','metric','direction','label','interest_metrics','focus_classes','class_metrics') if settings.get(k)}
    core.setdefault('goal',goal);core.setdefault('success_criteria',success)
    brief={'context_version':CONTEXT_VERSION,'latest_settings':core,'baseline':baseline,
        'current_execution':actual,'available_data':{k:settings[k] for k in ('data_type','sample_unit') if settings.get(k) and encoded_size(settings[k])<=1000 and not re.search(r'[A-Za-z]:[\\/]|^/',str(settings[k]))},'history':[],'previous_searches':[],
        'settings_revision':context.get('settings_revision'),'input_revision':context.get('input_revision'),
        'suggested_direction':suggested,'selection':{'history_total':len(history),'omitted_history':0,
          'policy':'whole relevant summaries only; raw samples, absolute paths, full code and old registration instructions are not sent'}}
    # Identity is full local context, independent of projection and prior searches.
    brief['context_identity']=_fingerprint({'version':CONTEXT_VERSION,'settings':settings,'input_revision':context.get('input_revision'),
          'baseline':baseline,'all_records':identities,'actual':actual})
    if encoded_size(brief)>CONTEXT_BYTES:
        raise ValueError('필수 연구 조건이 입력 예산을 넘습니다. 저장된 목표·성공 기준을 확인해 주세요. 임의로 자르지 않았습니다.')
    query=question+' '+json.dumps(actual,ensure_ascii=False)
    ordered=sorted(history,key=lambda r:(r['trial']==baseline,bool(r.get('failure')),len(terms(query)&terms(json.dumps(r,ensure_ascii=False))),r['trial']),reverse=True)
    for row in ordered:
        if len(brief['history'])>=6:break
        if encoded_size(row)>1200:continue
        brief['history'].append(row)
        if encoded_size(brief)>CONTEXT_BYTES:brief['history'].pop()
    brief['selection']['omitted_history']=len(history)-len(brief['history'])
    for path in sorted(paper_proposal.proposal_path(experiment,'LP-'+'0'*24).parent.glob('LP-*.json'),key=lambda p:(p.stem==parent_id,p.stat().st_mtime),reverse=True)[:10]:
        row=load_json(path);card=row.get('draft') or row.get('review_card') or {}
        item={'id':row.get('id'),'status':row.get('status'),'question':row.get('research_direction') or row.get('declared',{}).get('question'),
              'selected_idea':card.get('plan',{}).get('proposed_change') or card.get('idea',{}).get('title')}
        if encoded_size(item)>1300:continue
        brief['previous_searches'].append(item)
        if encoded_size(brief)>CONTEXT_BYTES:brief['previous_searches'].pop()
        if len(brief['previous_searches'])>=3:break
    return {'question':question,'problem':'저장된 목표에 맞는 근거와 개선 아이디어를 조사한다. 현재 상태는 기준 회차의 실행 기록을 우선한다.',
       'before':json.dumps(actual,ensure_ascii=False,separators=(',',':')),
       'fixed':'기준 회차의 평가 지표·검증 데이터·분할·라벨 정의를 유지한다. 변경이 필요하면 비교 불가 조건으로 명시한다.',
       'success':success,'method':'research_strategy','baseline':baseline,'source_hint':'','attachments':[],'brief':brief}
