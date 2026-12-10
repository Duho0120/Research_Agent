"""Conservative extraction of independent user requests, not keyword voting."""
import re

VERSION = 2
ENVIRONMENT_AXIS = 'execution_environment'


def environment_request(text):
    text=text.casefold()
    if not re.search(r'gpu|cpu|xpu|cuda|intel\s*arc|인텔\s*아크|젯슨|jetson|실행\s*환경|학습\s*장치',text):return None
    if re.search(r'(?:쓰|사용하|변경하|바꾸|전환하)지\s*(?:말|않)|유지|그대로|변경\s*없|\b(?:do not|don\x27t|avoid|without)\b',text):return None
    if re.search(r'현재|이미|기존',text) and not re.search(r'해줘|해주세요|전환|바꾸|바꿔|변경|원해|싶|switch|please',text):return None
    if not re.search(r'사용|활용|학습|훈련|구동|실행|돌리|돌려|전환|바꾸|바꿔|변경|옮|이동|테스트|배포|추론|use|train|run|switch|move',text):return None
    target='jetson' if re.search(r'jetson|젯슨',text) else 'xpu' if re.search(r'xpu|intel\s*arc|인텔\s*아크|arc\s*gpu',text) else 'cuda' if re.search(r'cuda|nvidia',text) else 'gpu' if 'gpu' in text else 'cpu' if 'cpu' in text else 'unspecified'
    # Explicit destination wins for "GPU 대신 CPU" and "CPU에서 GPU로".
    platform='jetson' if re.search(r'jetson|젯슨',text) else None
    destination=re.search(r'(cpu|gpu|xpu|cuda)(?:를|로|에서\s*실행)\s*(?:사용|학습|전환|실행|활용|돌|바꾸|바꿔|변경|옮)',text)
    if destination and not (destination[1]=='gpu' and target in {'xpu','cuda'}):target=destination[1]
    if platform and target=='jetson':
        target='cpu' if 'cpu' in text else 'cuda' if 'cuda' in text else 'gpu' if 'gpu' in text else 'jetson'
    return {'target':target,'phase':'inference' if re.search(r'추론|inference',text) and not re.search(r'학습|train',text) else 'training',
            'platform':platform,'researcher_requested':True,'unavailable_action':'stop_and_report'}


def extract_requests(text):
    """Only explicit techniques/actions are split; continuation prose is not an axis.

    This small rule path handles clear requests offline. Ambiguous prose is
    left to the existing interpreter rather than invented as a second request.
    """
    clauses=re.split(r'\n+|[;。]|(?<=[.!?])\s+|\s*(?:그리고|그\s*다음(?:에[는도]?)?|이후에는|하고\s*나서)\s*|(?<=하고)\s*|(?<=하며)\s*|(?<=하면서)\s*|(?<=말고)\s*|(?<=않고)\s*|\s+(?:and|then)\s+|(?:및|와|과)\s*(?=(?:학습률|배치|모델|앙상블|특성|피처|전처리|GPU|CPU|XPU|CUDA))',text,flags=re.I)
    result=[]
    for clause in clauses:
        clause=re.sub(r'^\s*(?:[-*]|\d+[.)])\s*','',clause).strip()
        if not clause:continue
        env=environment_request(clause)
        if env:
            result.append({'axis':ENVIRONMENT_AXIS,'text':clause,'execution_request':env})
            continue
        from .model_change_request import model_request
        if model_request(clause):
            result.append({'axis':'model_family','text':clause})
            continue
        if re.search(r'유지|고정|그대로|변경하지|바꾸지|쓰지|사용하지',clause):continue
        axis=None
        if re.search(r'앙상블|ensemble|voting|stacking|bagging|blend',clause,re.I):axis='model_ensemble'
        elif re.search(r'학습률|learning[_ -]?rate|하이퍼파라미터|배치\s*(?:크기|사이즈)|dropout|max_depth|n_estimators|dilation',clause,re.I):axis='hyperparameter_tuning'
        elif re.search(r'(?:특성|피처|feature|roi).*(?:추가|변경|바꾸|사용|활용|넣|제거|add|change)|(?:추가|add).*(?:feature|특성|피처)',clause,re.I):axis='feature_engineering'
        elif re.search(r'robustscaler|standardscaler|스케일러|결측치|정규화|전처리.*(?:변경|바꾸|적용)',clause,re.I):axis='preprocessing'
        elif re.search(r'(?:검증|분할|validation|split).*(?:바꾸|변경|재구성|검토|점검|change|review)',clause,re.I):axis='validation_review'
        elif re.search(r'(?:모델|model|st-gcn|transformer|xgboost|lightgbm|randomforest).*(?:바꾸|교체|변경|대신|시도|도입|switch|replace)',clause,re.I):axis='model_family'
        elif re.search(r'추가|교체|변경|제거|바꾸|replace|change|add',clause,re.I) and not re.search(r'개선안|이어|계속|유지|기록',clause):axis='user_insight'
        if axis:result.append({'axis':axis,'text':clause})
    # Repeated clauses about the same request (check XPU, move tensors, record
    # device) belong to one axis. Preserve first occurrence and input order.
    merged=[]
    for item in result:
        old=next((entry for entry in merged if entry['axis']==item['axis'] and (item['axis']!=ENVIRONMENT_AXIS or entry.get('execution_request')==item.get('execution_request'))),None)
        if old:
            old['text']+='\n'+item['text']
            if item.get('execution_request'):old['execution_request']=item['execution_request']
        else:merged.append(item)
    merged.sort(key=lambda item:0 if re.search(r'먼저|우선|first',item['text'],re.I) else 1)
    return merged


def device_matches(environment, request):
    if not isinstance(environment,dict):return False
    device=str(environment.get('device') or '').lower().split(':')[0]
    target=request.get('target')
    if request.get('platform')=='jetson' and environment.get('jetson') is not True:return False
    if target=='jetson':return environment.get('jetson') is True and bool(device)
    if target=='gpu':return device in {'cuda','xpu','mps'}
    return device==target if target in {'cpu','cuda','xpu'} else False


def is_environment_axis(axis):
    return str(axis or '').split(':')[0] in {ENVIRONMENT_AXIS,'execution_environment_change'}
