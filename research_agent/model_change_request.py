"""Carry researcher model intent separately from the broad improvement axis."""
import re

_FAMILY = re.compile(r'transformer|트랜스포머|st[- ]?gcn|cnn|lstm|gru|xgboost|lightgbm|catboost|random\s*forest|랜덤\s*포레스트', re.I)


def model_request(text):
    text = str(text or '')
    families = list(_FAMILY.finditer(text))
    strong_replace = bool(re.search(r'교체|대체|완전히|아예|replace|switch.*(?:model|모델)', text, re.I))
    extension = bool(re.search(r'추가|덧붙|결합|하이브리드|hybrid|add|attach|combine', text, re.I))
    tuning = bool(re.search(r'층|레이어|깊이|heads?|depth|layers?|파라미터|학습률|dropout', text, re.I))
    replacement = strong_replace or bool(not tuning and re.search(r'(?:모델|model).*(?:변경|바꾸|바꿔)', text, re.I))
    if not families and not replacement:
        return None
    if not families and not re.search(r'모델|model|backbone|백본',text,re.I):
        return None
    if not replacement and not extension and re.search(r'유지|그대로|하지\s*말|do not|keep|현재|이미',text,re.I):
        return None
    use_family = bool(families and re.search(r'사용|진행|정의|만들|전환|기반|use|build', text, re.I))
    if not replacement and not extension and (tuning or not use_family):
        return None
    destinations = [m for m in families if re.match(r'\s*(?:기반|(?:으)?로|based)', text[m.end():], re.I)]
    target = (destinations or families)[-1].group(0) if families else None
    return {'operation': 'replace' if replacement or not extension else 'extend',
            'target_family': target, 'request_text': text, 'intent_version': 1}


def selected_model_request(context):
    selected = context.get('user_insight_override') or context
    interpretation = selected.get('interpretation') or {}
    request = interpretation.get('model_request') or selected.get('model_request')
    if request:
        return request
    axis = selected.get('axis') or selected.get('active_axis')
    if str(axis or '').split(':')[0] != 'model_family':
        return None
    return model_request(selected.get('request_text') or selected.get('user_insight') or selected.get('raw_text'))


def instructions(request):
    if not request:
        return []
    if request['operation'] == 'extend':
        return ['Researcher model intent: extend the existing model with the requested component; do not silently replace it. Original request: '+request['request_text']]
    return [
        'Researcher model intent: REPLACE the model family with '+str(request.get('target_family') or 'a different model family')+'. Original request: '+request['request_text'],
        'This is a model-family replacement, not parameter refinement or an add-on to the old backbone. Replace the old predictive backbone; a hybrid retaining it does not satisfy this request.',
        'The one-axis rule permits replacing the complete model architecture and necessary input/output adapters. Keep dataset, labels, validation, metric and unrelated preprocessing unchanged.',
        'Initial-model instructions, reference architecture and base code describe history; they do not override this explicit replacement. Preserve the accepted execution device and unrelated training settings; report required compatibility changes.',
        'Return model_change_intent with operation="replace" and target_family matching the request. Explain the new prediction path and removal of the old backbone in change_details.',
    ]


def plan_intent_issues(plan, request):
    if not request or request['operation'] != 'replace':
        return []
    intent = plan.get('model_change_intent') or {}
    if intent.get('operation') != 'replace':
        return ['model_replacement_intent_missing']
    def family_key(value):
        return str(value or '').casefold().replace('트랜스포머','transformer').replace('랜덤포레스트','randomforest').replace(' ','').replace('-','')
    if request.get('target_family') and family_key(intent.get('target_family')) != family_key(request['target_family']):
        return ['model_replacement_target_mismatch']
    description = str(plan.get('candidate') or '')+' '+str(plan.get('change_details') or '')+' '+str(plan.get('keep_unchanged') or '')
    if re.search(r'(?:keep|retain|preserve).{0,35}(?:existing|base|old).{0,35}(?:backbone|architecture)|without replacing (?:the )?backbone|기존.{0,20}(?:백본|모델|구조).{0,15}(?:유지|보존)', description,re.I):
        return ['model_replacement_conflicts_with_retained_backbone']
    return []
