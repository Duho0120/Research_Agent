"""Lossless duplicate projection and measurable pre-call guards for paper tasks.

Stored approval packets are never rewritten. The smaller LLM view retains every
unique observation and paper source; original source IDs/hashes stay available.
"""
from copy import deepcopy
import hashlib
import json


def project_call(kwargs):
    value=deepcopy(kwargs)
    if value.get('name') not in {'need_sufficiency_review','need_transfer_review'}:return value
    content=value.get('content') or []
    if len(content)!=1 or content[0].get('type')!='input_text':return value
    try:packet=json.loads(content[0]['text'])
    except (ValueError,TypeError):return value
    if packet.get('llm_view'):return value
    snapshot=packet.get('snapshot') or {}
    question=packet.get('question') or {}
    observations={o.get('id'):o for o in snapshot.get('observations',[])}
    refs=question.get('observation_refs') or []
    if refs and all(observations.get(o.get('id'))==o for o in refs):
        question['observation_ids']=[o['id'] for o in refs]
        del question['observation_refs']
    for observation in snapshot.get('observations',[]):
        if observation.get('id')=='O-search-context':
            try:observation['statement']=json.loads(observation['statement'])
            except (ValueError,TypeError):raise ValueError('paper_context_requires_rebuild: incomplete legacy context JSON')
    packet['llm_view']={'version':1,'rule':'Repeated observation references resolve to the unchanged snapshot; structured JSON decoded without deleting fields.',
                        'source_record_sha256':packet.get('record_sha256')}
    content[0]['text']=json.dumps(packet,ensure_ascii=False,separators=(',',':'))
    return value


def policy_provider(base,provider,budget,callback):
    from research_knowledge.paper_service import Pause
    from .paper_runtime_policy import MAX_INPUT_BYTES
    class ObservedPolicy(base):
        def preflight(self,**kwargs):
            try:projected=project_call(kwargs)
            except ValueError as error:
                callback({'stage':kwargs.get('name'),'code':'input_limit','input_limit':self.max_input_bytes,'reason':str(error)})
                raise Pause('needs_input','입력 구성 수정 필요: 이전 요청의 맥락 JSON이 불완전합니다. 새 구성으로 요청을 준비해 주세요.') from error
            raw=len(json.dumps(kwargs,ensure_ascii=False,indent=2).encode('utf-8'))
            size=len(json.dumps(projected,ensure_ascii=False,indent=2).encode('utf-8'))
            report={'stage':kwargs.get('name'),'input_bytes':size,'original_input_bytes':raw,
                    'input_limit':self.max_input_bytes,'maximum_krw':str(self.maximum(size)*__import__('decimal').Decimal(str(self.budget.report()['policy'].get('krw_per_usd',2000)))),
                    'input_sha256':hashlib.sha256(json.dumps(projected,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                    'estimator':'conservative UTF-8 upper bound; not measured token usage'}
            try:result=super().preflight(**projected)
            except ValueError as error:
                text=str(error);code='input_limit' if 'byte limit' in text else 'budget_limit'
                report.update(code=code,budget_ready=False if code=='budget_limit' else None)
                callback(report)
                if code=='input_limit':
                    raise Pause('needs_input','입력 구성 수정 필요: '+str(size)+' / '+str(self.max_input_bytes)+'바이트.') from error
                # Let the original ValueError propagate instead of pre-converting to Pause here:
                # the Knowledge service's own stage code (service_runtime.execute) catches this
                # exact ValueError, confirms via task/usage counts that nothing was actually
                # called yet, and only then un-sticks its one-shot stage guard before raising
                # its own Pause('needs_budget', ...). Converting to Pause at this point would
                # skip that check, leaving resume permanently stuck on "already attempted".
                raise
            report.update(code=None,budget_ready=True);callback(report)
            return result
        def json_call(self,**kwargs):
            return super().json_call(**project_call(kwargs))
    return ObservedPolicy(provider,budget,max_input_bytes=MAX_INPUT_BYTES)
