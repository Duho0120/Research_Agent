"""Resolve a chat question's intent and trial references without research writes."""
import json
import math
import re


def read_object(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def topics_for(text):
    patterns={
        'split':r'검증|분할|분리|누수|시나리오|holdout|validation|split|leakage',
        'preprocessing':r'전처리|ROI|결측|표준화|정규화|preprocess|normaliz|imput',
        'model':r'모델|구조|파이프라인|model|architecture|pipeline|코드|code|transformer|ST.GCN',
        'plan':r'계획|예정|다음\s*(?:실험|회차)|plan|next\s+trial',
        'classes':r'클래스|정밀도|재현율|혼동행렬|class.wise|precision|recall|confusion',
        'scores':r'성능|점수|베스트|최고|score|best|accuracy|f1',
        'status':r'진행|상태|실패|오류|완료|멈|중단|status|fail|error',
        'data':r'데이터|특성|입력|샘플|data|feature|sample',
    }
    topics=[name for name,pattern in patterns.items() if re.search(pattern,text,re.I)]
    without_macro=re.sub(r'macro[-_ ]?f1|매크로\s*f1','',text,flags=re.I)
    if re.search(r'(?<![a-z0-9])f1(?![a-z0-9])',without_macro,re.I) and 'classes' not in topics:topics.append('classes')
    return topics


def _previous_context(messages):
    for message in reversed(messages[-6:]):
        if message.get('role')=='assistant':
            metadata=message.get('metadata') or message.get('metadata_json') or {}
            if isinstance(metadata,str):
                try:metadata=json.loads(metadata)
                except ValueError:metadata={}
            if isinstance(metadata,dict) and metadata.get('qa_context'):return metadata['qa_context']
        if message.get('role')=='user' and str(message.get('content') or '').strip():
            text=message['content']
            from .experiment_qa_retrieval import _requested_trials
            return {'topics':topics_for(text),'target_trials':sorted(_requested_trials(text)),'question':text}
    return {}


def _scored_trials(root,competition):
    base=root/'experiments'/competition;rows={}
    for path in base.glob('trial_*/metrics.json'):
        if not re.fullmatch(r'trial_\d+',path.parent.name):continue
        metrics=read_object(path)
        observation=read_object(path.parent/'internal/execution_observation.json')
        score=metrics.get('cv_score')
        if isinstance(score,(int,float)) and not isinstance(score,bool) and math.isfinite(score) and observation.get('status','completed')=='completed':
            rows[path.parent.name]=metrics
    return rows


def resolve_question(root,competition,selected,question,messages=()):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',competition or ''):raise ValueError('Invalid experiment identifier')
    from .experiment_qa_retrieval import _requested_trials
    explicit=sorted(_requested_trials(question))
    previous=_previous_context(messages)
    followup=bool(re.search(r'그럼|그러면|그\s*(?:회차|실험|결과|모델|방법)|그렇게|그것|이전\s*회차|좋아졌|향상됐|\bthat\b|what about',question,re.I))
    topics=topics_for(question)
    same_ui=previous.get('selected_trial',selected)==selected
    if (not explicit and same_ui and set(topics)&set(previous.get('topics',[]))
            and not re.search(r'현재|선택|이번|최신|최근|마지막|베스트|최고|전체|모든|지금까지|latest|best|\ball\b',question,re.I)):
        followup=True
    if followup and (not topics or re.search(r'그렇게|그것|그 방법',question)):
        topics=list(dict.fromkeys(topics+previous.get('topics',[])))
    explanatory=bool(re.search(r'일반적으로|뭐야|무엇인가|무슨\s*(?:뜻|의미)|개념|원리|차이|장단점|계산식|공식|이유|어떻게.*계산|왜.*(?:좋|필요|중요)|어떻게.*(?:좋|해야)|what is|difference|why.*(?:use|important)',question,re.I))
    anchored=bool(explicit or re.search(r'우리|이\s*실험|이번|현재|실제로|적용.*(?:됐|했|되어)|분리했|사용했|돌렸|베스트|최신|최근|회차|our|this experiment|best|latest',question,re.I))
    kind='mixed' if explanatory and (anchored or followup) else 'general' if explanatory else 'experiment'
    if re.search(r'^일반적으로|일반적인\s*(?:개념|원리)',question) and not anchored:kind='general'
    if re.search(r'어떻게.*(?:개선|높일)|어떤.*(?:개선|방법).*좋',question):kind='mixed'
    scored=_scored_trials(root,competition)
    ordered=sorted(scored,key=lambda x:int(x[6:]))
    all_trials=bool(re.search(r'전체|모든|회차별|지금까지|각\s*회차|\ball\b|history',question,re.I))
    if re.search(r'(?:전체|모든)\s*클래스|all\s+classes',question,re.I) and not re.search(r'회차별|지금까지|모든\s*회차|전체\s*회차',question):all_trials=False
    reason='selected_trial';targets=[]
    if explicit:targets=explicit;reason='explicit_trial'
    elif (not all_trials and re.search(r'베스트|최고|\bbest\b',question,re.I)
          and re.search(r'리더보드|제출\s*점수|leaderboard|\blb\b',question,re.I)):
        from .experiment_qa_retrieval import _structured_trial_rows
        candidates=[row for row in _structured_trial_rows(root,competition) if isinstance(row.get('lb_score'),(int,float)) and math.isfinite(row['lb_score'])]
        if candidates:
            choose=min if candidates[-1].get('objective')=='minimize' else max
            targets=[choose(candidates,key=lambda row:row['lb_score'])['trial_id']]
        reason='best_leaderboard_score'
    elif not all_trials and re.search(r'베스트|최고|\bbest\b',question,re.I) and ordered:
        reference=scored[ordered[-1]];candidates=list(ordered)
        if reference.get('personal_comparison_id'):
            from .personal_trial_context import comparison_key
            reference_key=comparison_key(competition,ordered[-1],reference)
            candidates=[trial for trial in ordered if comparison_key(competition,trial,scored[trial])==reference_key]
        objective=reference.get('objective','maximize')
        candidates=[trial for trial in candidates if scored[trial].get('metric')==reference.get('metric') and scored[trial].get('objective','maximize')==objective]
        if candidates:targets=[(min if objective=='minimize' else max)(candidates,key=lambda trial:scored[trial]['cv_score'])]
        reason='best_comparable_local_score'
        if (targets and re.search(r'최신|최근|마지막|latest',question,re.I)
                and re.search(r'비교|구분|차이|각각|함께|\bvs\b|compare',question,re.I)):
            targets=list(dict.fromkeys([*targets,ordered[-1]]));reason='best_and_latest_comparison'
    elif all_trials:
        targets=ordered or sorted({p.name for p in (root/'experiments'/competition).glob('trial_*') if re.fullmatch(r'trial_\d+',p.name)})
        reason='all_trials'
    elif re.search(r'최신|최근|마지막|latest',question,re.I) and 'plan' not in topics:
        targets=ordered[-1:];reason='latest_completed_trial'
    elif ('status' in topics and re.search(r'현재|지금|진행|멈|중단|실패|오류|status|fail|error',question,re.I)):
        loop=read_object(root/'demo_workspaces/_runtime/auto_loop_state.json')
        if loop.get('competition')==competition:
            target=(loop.get('current_trial') or loop.get('next_trial')) if loop.get('status') in {'running','starting','resuming','failed'} else loop.get('last_completed_trial')
            if re.fullmatch(r'trial_\d+',target or ''):targets=[target];reason='current_execution_state'
    elif followup and previous.get('target_trials'):
        targets=list(previous['target_trials']);reason='conversation_reference'
        if re.search(r'이전\s*회차',question):
            number=int(targets[0][6:]);targets=[f'trial_{number-1:03}'] if number>1 else []
            reason='previous_trial'
    elif 'plan' in topics and re.search(r'다음|최신|현재|예정|next|latest',question,re.I):
        from .trial_artifacts import read_trial_json
        pending=[p.name for p in (root/'experiments'/competition).glob('trial_*') if re.fullmatch(r'trial_\d+',p.name) and p.name not in scored and read_trial_json(p,'demo_experiment_plan.json')]
        targets=sorted(pending,key=lambda x:int(x[6:]))[:1];reason='pending_plan'
    if not targets and reason=='selected_trial':
        targets=[selected] if re.fullmatch(r'trial_\d+',selected or '') else ordered[-1:]
    return {'schema_version':1,'question':question,'kind':kind,'topics':topics or ['overview'],
            'selected_trial':selected,
            'target_trials':targets,'selection_reason':reason,'followup':followup,
            'all_trials':all_trials,'comparison_basis':'verified matching evaluation conditions when available'}
