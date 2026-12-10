import json
import pytest
from research_agent.user_insight_policy import interpret_user_insight
from research_agent.model_change_request import model_request, plan_intent_issues
from research_agent.demo_one_cycle import _is_delta_patch_context, build_demo_plan_payload
from research_agent.contract_coding import _build_prompt, _apply_response


@pytest.mark.parametrize('family',['transformer','CNN','LSTM','XGBoost'])
def test_new_family_use_is_replacement_not_refinement(family):
    interpretation=interpret_user_insight(f'다음 실험부터는 {family} 기반 모델을 정의해서 진행해줘')
    assert interpretation['axis']=='model_family'
    request=interpretation['model_request']
    assert request['operation']=='replace' and request['target_family'].lower()==family.lower()
    context={'source_trial_id':'trial_006','decision_context':{'active_axis':'model_family','axis_attempt_count':1},
             'user_insight_override':{'interpretation':interpretation}}
    assert not _is_delta_patch_context(context)
    payload=build_demo_plan_payload(context,model='test')
    assert 'REPLACE' in payload['input'][0]['content']
    assert 'one small ML pipeline patch' not in json.dumps(payload)


def test_explicit_extension_still_uses_patch_path():
    i=interpret_user_insight('ST-GCN은 유지하고 Transformer 헤드를 추가해줘')
    assert i['model_request']['operation']=='extend'
    assert _is_delta_patch_context({'source_trial_id':'trial_001','user_insight_override':{'interpretation':i},
                                   'decision_context':{'active_axis':'model_family','axis_attempt_count':1}})


@pytest.mark.parametrize('text',['모델의 dropout을 변경해줘','Transformer 레이어를 2층으로 늘려줘',
                                'ROI 특성을 추가해줘','현재 Transformer를 사용하고 있어'])
def test_unrelated_requests_are_not_model_replacement(text):
    assert model_request(text) is None


def test_gpu_request_stays_environment_axis():
    assert interpret_user_insight('Intel Arc GPU를 사용해서 모델을 학습해줘')['axis']=='execution_environment'


def test_replacement_can_rewrite_model_but_nothing_else(tmp_path):
    model=tmp_path/'model.py';model.write_text('old source')
    handoff={'project_root':str(tmp_path),'allowed_paths':['model.py'],
             'base_code_restored':['model.py'],'model_replacement':True}
    new='def fit(samples): return {}\ndef predict(fitted,sample): return {"label":0}\n'
    result=_apply_response(handoff,{'files':[{'path':'model.py','content':new}]})
    assert not result['issues'] and model.read_text()==new
    refused=_apply_response(handoff,{'files':[{'path':'data_loader.py','content':new}]})
    assert refused['issues'] and not (tmp_path/'data_loader.py').exists()
    normal={**handoff,'model_replacement':False}
    assert _apply_response(normal,{'files':[{'path':'model.py','content':new}]})['issues']
    prompt=_build_prompt('example',plan='Replace the backbone',primary_axis='model_family',writable=['model.py'],
                         loader_sample=None,feedback=None,base_code={'model.py':'old source'},model_replacement=True)
    assert '<the complete file>' in prompt
    assert 'at most 2 patch_updates' not in prompt
    assert 'historical reference code' in prompt


def test_old_hybrid_plan_does_not_satisfy_replacement():
    request=model_request('Transformer 기반 모델로 교체해줘')
    assert plan_intent_issues({},request)==['model_replacement_intent_missing']
    plan={'model_change_intent':{'operation':'replace','target_family':'Transformer'},
          'candidate':{'description':'Keep the base ST-GCN backbone and add attention'}}
    assert plan_intent_issues(plan,request)==['model_replacement_conflicts_with_retained_backbone']
    plan['candidate']={'description':'Use linear embeddings and Transformer encoder instead of the old backbone'}
    assert not plan_intent_issues(plan,request)


def test_registered_intent_reaches_handoff_and_code_writer(tmp_path,monkeypatch):
    from research_agent import contract_coding as coding
    from research_agent import user_insight_policy as insights
    from research_agent import personal_experiment
    import research_agent.agents.code_writer_adapter as adapter
    from unittest.mock import Mock
    interpretation=interpret_user_insight('다음 실험부터는 transformer 기반 모델을 정의해서 진행해줘')
    row={'axis':'model_family','interpretation':interpretation,'request_text':interpretation['model_request']['request_text']}
    plan={'model_change_intent':{'operation':'replace','target_family':'transformer'}}
    (tmp_path/'demo_experiment_plan.json').write_text(json.dumps(plan))
    monkeypatch.setattr(coding,'trial_dir',lambda *args:tmp_path)
    monkeypatch.setattr(coding,'load_execution_profile',lambda *args:{'project_root':str(tmp_path)})
    monkeypatch.setattr(coding,'_restore_base_code',lambda *args:({'model.py':'class OldBackbone: pass'},[]))
    monkeypatch.setattr(personal_experiment,'settings_for_planner',lambda *args:None)
    monkeypatch.setattr(insights,'_insight_for_target_trial',lambda *args:row)
    monkeypatch.setattr(coding,'log_decision',Mock())
    monkeypatch.setattr(adapter,'_record_response_token_usage',lambda *args,**kwargs:{})
    handoff=coding.build_contract_handoff('example','trial_002',plan='Replace old backbone with transformer',primary_axis='model_family',source_trial_id='trial_001')
    assert handoff['model_replacement']
    assert 'REPLACE' in handoff['prompt'] and 'at most 2 patch_updates' not in handoff['prompt']
    source='class NewTransformer: pass\ndef fit(samples): return NewTransformer()\ndef predict(fitted,sample): return {"label":0}\n'
    class Client:
        def create_response(self,payload):
            assert payload['max_output_tokens']==16384
            return {'output_text':json.dumps({'files':[{'path':'model.py','content':source}],'summary':'Replace backbone'})}
    result=coding.run_contract_code_writer('example','trial_002',handoff,client=Client())
    assert result['status']=='accepted'
    assert 'OldBackbone' not in (tmp_path/'model.py').read_text()
    assert not coding.validate_contract_code(tmp_path,handoff,['model.py'])


def test_replacement_transformer_trains_and_predicts_on_synthetic_data(tmp_path):
    import importlib.util
    import torch
    source='''import torch
from torch import nn
class SequenceTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Linear(6,8)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(8,2,16,dropout=0,batch_first=True),1,enable_nested_tensor=False)
        self.output=nn.Linear(8,2)
    def forward(self,x):
        return self.output(self.encoder(self.embedding(x)).mean(1))
def fit(samples):
    torch.manual_seed(42)
    model=SequenceTransformer()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    x=torch.tensor([s['sequence'] for s in samples],dtype=torch.float32)
    y=torch.tensor([s['label'] for s in samples])
    for _ in range(2):
        optimizer.zero_grad()
        loss=nn.functional.cross_entropy(model(x),y)
        loss.backward()
        optimizer.step()
    return model.eval()
def predict(model,sample):
    with torch.no_grad():
        return {'label':int(model(torch.tensor([sample['sequence']],dtype=torch.float32)).argmax(1).item())}
'''
    (tmp_path/'model.py').write_text('class OldBackbone: pass')
    handoff={'project_root':str(tmp_path),'allowed_paths':['model.py'],
             'base_code_restored':['model.py'],'model_replacement':True}
    assert not _apply_response(handoff,{'files':[{'path':'model.py','content':source}]})['issues']
    spec=importlib.util.spec_from_file_location('isolated_replacement',tmp_path/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    inputs=[{'sequence':[[float((i+j)%3)/3 for j in range(6)] for _ in range(4)],'label':i%2} for i in range(8)]
    fitted=module.fit(inputs)
    assert isinstance(fitted.encoder,torch.nn.TransformerEncoder)
    assert all('OldBackbone' not in type(item).__name__ for item in fitted.modules())
    assert module.predict(fitted,{'sequence':inputs[0]['sequence']})['label'] in {0,1}
