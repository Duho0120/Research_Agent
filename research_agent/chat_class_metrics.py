"""Read-only, trial-owned measured evidence for class-performance questions."""
import json
import math
import re

PREFIX = 'measured:class_metrics:'


def is_class_question(question):
    text=question.casefold()
    if re.search(r'클래스|\bclasses?\b|class[-_]wise|정밀도|재현율|precision|recall|혼동행렬|confusion',text):return True
    text=re.sub(r'macro[-_ ]?f1|매크로\s*f1','',text)
    return bool(re.search(r'(?<![a-z0-9])f1(?![a-z0-9])',text))


def _read(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def _number(value):
    return value if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None


def mentions_class_name(root,competition,question):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',competition or '') or not re.search(r'성능|점수|정확도|performance|score',question,re.I):return False
    normalized=re.sub(r'\s+','',question.casefold())
    from execution_core.progress_metadata import clean_label_names
    for path in (root/'experiments'/competition).glob('trial_*/metrics.json'):
        metrics=_read(path)
        names=metrics.get('class_label_names') or _read(path.parent/'internal/personal_runtime_context.json').get('profile',{}).get('class_label_names') or {}
        for name in clean_label_names(names).values():
            name=re.sub(r'\s+','',name.casefold())
            if len(name)>=2 and not name.isdigit() and name in normalized:return True
    return False


def measured_evidence(root,competition,trial_id,question,requested):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',competition or ''):return []
    base=root/'experiments'/competition
    measured={p.name:_read(p/'metrics.json') for p in base.glob('trial_*') if re.fullmatch(r'trial_\d+',p.name) and (p/'metrics.json').is_file()}
    measured={key:value for key,value in measured.items() if value}
    observations={key:_read(base/key/'internal/execution_observation.json') for key in measured}
    ordered=sorted((key for key in measured if not observations[key] or observations[key].get('status')=='completed'),key=lambda key:int(key[6:]),reverse=True)
    reason='explicit_trial'
    if requested:targets=sorted(requested)
    elif re.search(r'베스트|best',question,re.I):
        from .chat_question_context import resolve_question
        targets=resolve_question(root,competition,trial_id,question)['target_trials'];reason='best_comparable_local_score'
    elif re.search(r'비교|전체|모든|회차별|compare|all',question,re.I):targets=ordered;reason='trial_comparison'
    elif trial_id in measured and not re.search(r'최신|최근|마지막|latest',question,re.I):targets=[trial_id];reason='selected_trial'
    elif trial_id and re.search(r'현재|선택',question):targets=[trial_id];reason='selected_trial'
    else:targets=ordered[:1];reason='latest_measured_trial'
    if not targets:targets=[trial_id] if re.fullmatch(r'trial_\d+',trial_id or '') else []
    result=[]
    for target in targets:
        if not re.fullmatch(r'trial_\d+',target or ''):continue
        metrics=measured.get(target,{})
        report=metrics.get('classification_report') or {}
        latest_status=observations.get(target,{}).get('status')
        if latest_status and latest_status!='completed':report={}
        frozen=_read(base/target/'internal/personal_runtime_context.json')
        from execution_core.progress_metadata import clean_label_names
        names=clean_label_names(metrics.get('class_label_names') or frozen.get('profile',{}).get('class_label_names') or {})
        classes=[{'label_id':str(label),'name':names.get(str(label),'클래스 '+str(label)),
                  **{key:_number(values.get(key)) for key in ('f1','precision','recall','support')}}
                 for label,values in (report.get('classes') or {}).items() if isinstance(values,dict)]
        condition=metrics.get('personal_comparison_id')
        if condition and frozen.get('comparison_id')==condition:
            try:
                from .personal_trial_context import comparison_id,digest
                condition=comparison_id(frozen['profile'],frozen['manifest'],frozen['loader'])+':'+digest(metrics.get('split') or {})
            except (KeyError,TypeError):pass
        source=f'experiments/{competition}/{target}/metrics.json'
        payload={'evidence_kind':'measured_class_metrics','trial_id':target,'selection_reason':reason,
                 'measurement_status':'measured' if classes else 'not_measured',
                 'latest_attempt_status':latest_status,'requested_trial_count':len(targets),
                 'source':source if metrics else f'{target} 결과 조회 (metrics.json 없음)','metric':metrics.get('metric'),'objective':metrics.get('objective'),
                 'cv_score':_number(metrics.get('cv_score')),'evaluation_condition':condition,
                 'classes':classes,'confusion_matrix':report.get('confusion_matrix') if re.search(r'혼동행렬|confusion',question,re.I) else None,
                 'matrix_label_ids':report.get('labels'),
                 'comparison_rule':'Only interpret differences as improvements with matching verified evaluation conditions and label meanings. Null values are unmeasured; never substitute plan values.'}
        if payload['confusion_matrix'] is not None:
            payload['confusion_matrix']=[[_number(value) for value in row] for row in payload['confusion_matrix'] if isinstance(row,list)]
        if len(json.dumps(payload,ensure_ascii=False))>6000 and payload['confusion_matrix'] is not None:
            payload['confusion_matrix']=None;payload['confusion_matrix_omitted']=True
        payload['unshown_class_count']=0
        while len(json.dumps(payload,ensure_ascii=False))>6000 and payload['classes']:
            payload['classes'].pop();payload['unshown_class_count']+=1
        if len(json.dumps(payload,ensure_ascii=False))>6000:
            payload['confusion_matrix']=None;payload['confusion_matrix_omitted']=True
        result.append((PREFIX+target,json.dumps(payload,ensure_ascii=False,allow_nan=False),110.0))
    return result


def render_local_answer(evidence):
    lines=[];sources=[]
    for source,text in evidence:
        if not source.startswith(PREFIX):continue
        try:payload=json.loads(text)
        except ValueError:continue
        trial=payload['trial_id'];sources.append(payload['source'])
        reason={'explicit_trial':'지정한 회차','selected_trial':'선택된 회차','latest_measured_trial':'최근 평가 기록','trial_comparison':'회차 비교'}.get(payload['selection_reason'],payload['selection_reason'])
        lines.append(f"{trial} · 클래스별 실제 평가 결과 ({reason})")
        if not payload['classes']:
            lines.append('클래스별 성능은 미측정이거나 결과 기록이 없습니다.')
            continue
        lines.extend(['| 클래스 | F1 ↑ | Precision ↑ | Recall ↑ | 검증 샘플 |','|---|---:|---:|---:|---:|'])
        for item in payload['classes']:
            def fmt(key):
                value=item.get(key)
                return '미측정' if value is None else str(int(value)) if key=='support' else f'{value:.4f}'
            name=str(item['name']).replace('|','\\|').replace('\n',' ')
            lines.append('| '+name+' | '+' | '.join(fmt(key) for key in ('f1','precision','recall','support'))+' |')
        if payload.get('unshown_class_count'):lines.append(f"근거 길이 제한으로 {payload['unshown_class_count']}개 클래스는 이번 답변에 포함되지 않았습니다.")
        matrix=payload.get('confusion_matrix');labels=payload.get('matrix_label_ids')
        if isinstance(matrix,list) and isinstance(labels,list) and len(matrix)==len(labels):
            names={item['label_id']:str(item['name']).replace('|','\\|') for item in payload['classes']}
            lines.extend(['혼동행렬 · 행은 실제, 열은 예측 클래스',
                          '| 실제 / 예측 | '+' | '.join(names.get(str(label),str(label)) for label in labels)+' |',
                          '|---|'+'---:|'*len(labels)])
            for label,row in zip(labels,matrix):
                lines.append('| '+names.get(str(label),str(label))+' | '+' | '.join('미측정' if value is None else str(int(value)) for value in row)+' |')
    if not sources:return None
    if len(sources)>1:lines.append('회차별 실측값입니다. 평가 조건과 클래스 정의를 확인하지 않은 증감은 개선으로 해석하지 않습니다.')
    if len(sources)<payload.get('requested_trial_count',len(sources)):
        lines.append(f"근거 길이 제한으로 요청한 {payload['requested_trial_count']}개 회차 중 {len(sources)}개 회차를 표시했습니다.")
    lines.append('근거: '+', '.join(sources))
    return '\n'.join(lines),sources
