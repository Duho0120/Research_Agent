from copy import deepcopy
import json

from research_agent.prompt_efficiency import (
    cache_stable_prefix, deduplicate_settings, evidence_for_prompt,
)


def test_exact_dedup_preserves_other_fields_and_different_revisions():
    settings = {'settings': {'goal': 'retain me'}, 'input_revision': 4,
                'prepared_data': {'data_catalog': {'columns': ['x']},
                                  'input_contract': {'features': ['y']}}}
    original = deepcopy(settings)
    result = deduplicate_settings(settings, {'data_catalog': {'columns': ['x']},
                                            'input_contract': {'features': ['x']}}, location='Data')
    assert settings == original
    assert 'data_catalog' not in result['prepared_data']
    assert result['prepared_data']['input_contract'] == settings['prepared_data']['input_contract']
    assert result['settings'] == settings['settings']
    assert result['input_revision'] == 4
    assert result['prepared_data']['same_prompt_references'] == {'data_catalog': 'Data.data_catalog'}
    bound = deduplicate_settings(settings, {'input_contract': {'features': ['y']}},
                                 location={'input_contract': 'Actual bound input contract'})
    assert bound['prepared_data']['same_prompt_references']['input_contract'] == 'Actual bound input contract'


def _pack():
    return {'status': 'ready', 'references': {'trial_016': {'settings': {'learning_rate': .00075}}},
            'requirements': [{'attempts': [{'trial_id': 'trial_017', 'values': {'learning_rate': .0006}}]}],
            'symbol_values': {'executed_lr_trial_016': .00075},
            'attempt_history': [
                {'trial_id': 'trial_016', 'axis': 'optimizer', 'execution_status': 'failed',
                 'settings': {'learning_rate': .00075, 'custom_temperature': .3, 'loss': .8, 'epoch': 5}},
                {'trial_id': 'trial_017', 'axis': 'backbone', 'score': {'cv_score': .5},
                 'settings': {'learning_rate': .0006, 'width': 192, 'scope': 'training only'}}]}


def test_code_writer_filters_only_optional_history_prerequisites_stay_exact():
    pack = _pack()
    original = deepcopy(pack)
    result = evidence_for_prompt(pack, role='code_writer', axis='backbone')
    assert pack == original
    assert result['attempt_history'] == [pack['attempt_history'][1]]
    for key in ('requirements', 'references', 'symbol_values', 'status'):
        assert result[key] == pack[key]
    assert result['prompt_history_view']['unrelated_attempts_omitted'] == 1
    # Unknown axis retains all evidence, rather than guessing which is relevant.
    assert evidence_for_prompt(pack, role='code_writer')['attempt_history'] == pack['attempt_history']


def test_planner_keeps_every_outcome_and_unknown_config_and_full_active_axis():
    pack = _pack()
    result = evidence_for_prompt(pack, role='planner', axis='backbone')
    assert len(result['attempt_history']) == 2
    assert result['attempt_history'][0]['execution_status'] == 'failed'
    assert result['attempt_history'][0]['settings'] == {'learning_rate': .00075, 'custom_temperature': .3}
    assert result['attempt_history'][1] == pack['attempt_history'][1]
    assert result['references'] == pack['references']
    assert result['requirements'] == pack['requirements']
    pack['attempt_history'][0]['settings'].update(loss='log_loss', preprocessing='fixed imputation', trial_change='median filter')
    config = evidence_for_prompt(pack, role='planner')['attempt_history'][0]['settings']
    assert config['loss'] == 'log_loss'
    assert config['preprocessing'] == 'fixed imputation'
    assert config['trial_change'] == 'median filter'


def test_cache_boundary_preserves_every_character_and_role_and_medium():
    payload = {'model': 'gpt-6.1-sol', 'reasoning': {'effort': 'medium'},
               'input': [{'role': 'developer', 'content': 'schema'},
                         {'role': 'user', 'content': 'EXACT CODE\n## Dynamic\nnew values'}]}
    original = deepcopy(payload)
    result = cache_stable_prefix(payload, boundary='\n## Dynamic')
    assert payload == original
    assert result['reasoning'] == payload['reasoning']
    assert result['input'][0] == payload['input'][0]
    blocks = result['input'][1]['content']
    assert ''.join(b['text'] for b in blocks) == payload['input'][1]['content']
    assert blocks[0]['prompt_cache_breakpoint'] == {'mode': 'explicit'}
    assert 'prompt_cache_breakpoint' not in blocks[1]
    assert result['prompt_cache_options'] == {'mode': 'explicit', 'ttl': '30m'}
    for provider, model in [('anthropic', 'gpt-6.1-sol'), ('openai', 'gpt-5.5'), ('openai', 'gpt-5-mini')]:
        other = {**payload, 'model': model}
        assert cache_stable_prefix(other, boundary='\n## Dynamic', provider=provider) == other
    assert cache_stable_prefix(payload, boundary='missing') == payload


def test_both_planner_paths_deduplicate_only_with_present_counterpart():
    from research_agent.demo_one_cycle import build_demo_plan_payload, build_delta_plan_payload
    context = {'personal_settings': {'prepared_data': {'data_catalog': {'columns': {}},
                                                     'input_contract': {'target': 'y'}}},
               'data_profile': {'data_catalog': {'columns': {}}, 'input_contract': {'target': 'y'}},
               'execution_evidence_history': _pack()}
    original = deepcopy(context)
    for builder in (build_demo_plan_payload, build_delta_plan_payload):
        payload = builder(context, model='gpt-6.1-sol')
        text = payload['input'][1]['content']
        header = '## Delta Context' if builder == build_delta_plan_payload else '## Structured Demo Context'
        compact, _ = json.JSONDecoder().raw_decode(text.split(header, 1)[1].lstrip())
        assert compact['personal_settings']['prepared_data']['same_prompt_references']
        assert 'data_catalog' not in compact['personal_settings']['prepared_data']
        assert len(compact['execution_evidence_history']['attempt_history']) == 2
    assert context == original


def test_cache_shared_contract_boundary_survives_baseline_and_trial_changes():
    boundaries = ('\n## Code', '\n## Trial')
    first_blocks = []
    for baseline in ('model version A', 'different model version B'):
        payload = {'model': 'gpt-6.1-sol', 'input': [{'role': 'user',
            'content': 'shared contract and sample\n## Code\n' + baseline + '\n## Trial\nnew constraints'}]}
        result = cache_stable_prefix(payload, boundary=boundaries)
        blocks = result['input'][0]['content']
        assert len(blocks) == 3
        assert ''.join(b['text'] for b in blocks) == payload['input'][0]['content']
        assert all('prompt_cache_breakpoint' in b for b in blocks[:2])
        assert 'prompt_cache_breakpoint' not in blocks[-1]
        first_blocks.append(blocks[0])
    assert first_blocks[0] == first_blocks[1]


def test_baseline_code_is_exact_and_precedes_trial_specific_evidence():
    from research_agent.contract_coding import _build_prompt
    source = 'def fit(samples):\n    return "keep exact source"\n'
    text = _build_prompt('isolated', plan='change width', primary_axis='backbone',
                         writable=['model.py'], loader_sample=None, feedback=None,
                         base_code={'model.py': source}, execution_evidence=_pack())
    assert source.strip() in text
    assert text.index(source.strip()) < text.index('## Current trial execution context')
    assert '0.00075' in text and '0.0006' in text
