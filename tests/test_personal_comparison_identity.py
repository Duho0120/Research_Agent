import copy
import json
import pytest
from research_agent.personal_trial_context import comparison_id, comparison_key, best_comparable, same_evaluation_conditions


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    profile = {'metric':'macro_f1','objective':'maximize','target_keys':['label'],
               'classification_labels':[0,1], 'class_label_names':{'0':'normal','1':'exit'},
               'personal_evaluation_policy':{'label':'0=normal, 1=exit'},
               'split_strategy':'predefined','split_seed':42}
    def save(trial, score, *, changes=None, manifest=None, loader='loader', split=None, legacy_id=None):
        p = {**copy.deepcopy(profile), **(changes or {})}
        m = manifest or {'files':[{'sha256':'data-v1'}]}
        condition = legacy_id or comparison_id(p,m,loader)
        metrics = {'trial_id':trial,'metric':p['metric'],'objective':p['objective'],
                   'cv_score':score,'personal_comparison_id':condition,
                   'split':split or {'fingerprint':'fixed-holdout','seed':42}}
        folder=tmp_path/'experiments/example'/trial
        (folder/'internal').mkdir(parents=True, exist_ok=True)
        (folder/'metrics.json').write_text(json.dumps(metrics))
        (folder/'internal/personal_runtime_context.json').write_text(json.dumps(
            {'profile':p,'manifest':m,'loader':loader,'comparison_id':condition}))
        return metrics
    return save


def test_display_cleanup_and_device_change_do_not_promote_worse_trial(history):
    a=history('trial_003',.6235,legacy_id='old-id',changes={'python':'cpu',
              'class_label_names':{'description 0':'normal','1':'exit.'}})
    b=history('trial_004',.6151,legacy_id='new-id',changes={'python':'xpu'})
    assert same_evaluation_conditions('example','trial_003',a,'trial_004',b)
    assert best_comparable('example','trial_004',b)['trial_id']=='trial_003'


@pytest.mark.parametrize('change',[
    {'changes':{'metric':'accuracy'}}, {'changes':{'objective':'minimize'}},
    {'changes':{'classification_labels':[0,1,2]}},
    {'changes':{'personal_evaluation_policy':{'label':'0=exit, 1=normal'}}},
    {'changes':{'split_seed':7}}, {'manifest':{'files':[{'sha256':'data-v2'}]}},
    {'loader':'changed loader'}, {'split':{'fingerprint':'different-holdout','seed':42}},
])
def test_real_condition_changes_remain_separate(history,change):
    a=history('trial_003',.9)
    b=history('trial_004',.4,**change)
    assert not same_evaluation_conditions('example','trial_003',a,'trial_004',b)
    assert best_comparable('example','trial_004',b) is None


def test_regression_lower_score_wins(history):
    options={'metric':'mae','objective':'minimize','classification_labels':None}
    history('trial_003',2,changes=options,legacy_id='before')
    b=history('trial_004',3,changes={**options,'class_label_names':{}},legacy_id='after')
    assert best_comparable('example','trial_004',b)['cv_score']==2


def test_missing_historical_evidence_is_not_assumed_equal(history):
    a=history('trial_003',.9)
    b=history('trial_004',.4)
    assert comparison_key('example','trial_003',{**a,'personal_comparison_id':None}) is None
    assert not same_evaluation_conditions('example','trial_003',{**a,'personal_comparison_id':'unattached'},'trial_004',b)


def test_render_reuses_conditions_without_changing_any_comparison(history, monkeypatch):
    from research_agent import personal_trial_context as context
    from research_agent.trial_class_comparison import render_class_comparison, _render_class_comparison
    from unittest.mock import Mock
    for index in range(1, 9):
        history(f'trial_{index:03}', index / 10)
    expected = _render_class_comparison('example', container_id='class-comparison-panel')
    actual_key = Mock(wraps=context._comparison_key)
    monkeypatch.setattr(context, '_comparison_key', actual_key)
    assert render_class_comparison('example') == expected
    assert actual_key.call_count == 8


def test_scope_does_not_leak_scores_to_new_requests_or_threads(history):
    from concurrent.futures import ThreadPoolExecutor
    from research_agent.personal_trial_context import comparison_read_scope
    history('trial_001', .9)
    history('trial_002', .8)
    target = history('trial_003', .7)
    with comparison_read_scope():
        assert best_comparable('example', 'trial_003', target)['trial_id'] == 'trial_001'
        history('trial_001', .1)
        # A concurrent/new request sees new data, not another request's cache.
        def new_request():
            with comparison_read_scope():
                return best_comparable('example', 'trial_003', target)['trial_id']
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(new_request).result() == 'trial_002'
        assert best_comparable('example', 'trial_003', target)['trial_id'] == 'trial_001'
    assert best_comparable('example', 'trial_003', target)['trial_id'] == 'trial_002'
    with comparison_read_scope():
        assert best_comparable('example', 'trial_003', target)['trial_id'] == 'trial_002'


def test_scoped_conditions_still_distinguish_validation_membership(history):
    from research_agent.personal_trial_context import comparison_read_scope
    metrics = history('trial_001', .9)
    with comparison_read_scope():
        key = comparison_key('example', 'trial_001', metrics)
        changed = {**metrics, 'split': {'fingerprint': 'different'}}
        assert comparison_key('example', 'trial_001', changed) != key
