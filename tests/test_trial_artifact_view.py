import http.client
import json
import threading
import shutil
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

import pytest

from research_agent.trial_artifact_view import NOTICE, annotate_lines, artifact_view
from research_agent.trial_change_summary import brief_change


def test_plan_emphasis_excludes_maintained_and_informational_lines():
    text = '# 실험 계획\n\n## 그대로 유지\n- 모델 유지\n\n## 이번 회차 변경\n- 학습률: 0.002\n- 분할 유지\n- **Prerequisite Gate:** 기록 확인\n- 기준값 관련 주의: 추정 금지\n\n## 성공 기준\n- 점수 상승\n'
    lines = annotate_lines(text, kind='plan', base_content='## 이번 회차 변경\n- 학습률: 0.001\n',
                           axis='model_hyperparameters:learning_rate', observed=False, has_base=True)
    assert ''.join(line['text'] for line in lines) == text
    assert [line['text'].strip() for line in lines if line['changed']] == ['- 학습률: 0.002']


def test_pipeline_emphasis_uses_target_stage_and_never_score_differences():
    base = '### 1. 전처리\n- 표준화\n### 2. 학습\n- 학습률: .001\n### 3. 평가\n- 검증 점수: .8\n'
    text = '### 1. 전처리\n- 정규화\n### 2. 학습\n- 학습률: .002\n### 3. 평가\n- 검증 점수: .9\n'
    lines = annotate_lines(text, kind='structure', base_content=base,
                           axis='model_hyperparameters:learning_rate', observed=True, has_base=True)
    assert [line['text'].strip() for line in lines if line['changed']] == ['- 학습률: .002']


def test_missing_execution_evidence_does_not_color_pipeline_changes():
    lines = annotate_lines('### 학습\n- lr .002\n', kind='structure', base_content='### 학습\n- lr .001\n',
                           axis='model_hyperparameters:learning_rate', observed=False, has_base=True)
    assert not any(line['changed'] for line in lines)


def test_initial_trial_does_not_pretend_to_compare_a_base():
    lines = annotate_lines('## 이번 회차 변경\n- 새 모델\n', kind='plan', base_content='',
                           axis='model_family', observed=True, has_base=False)
    assert not any(line['changed'] for line in lines)


def test_code_blocks_are_preserved_as_text_without_inferred_changes():
    text = '## 이번 회차 변경\n```python\n<script>alert(1)</script>\n```\n'
    lines = annotate_lines(text, kind='plan', base_content='', axis='model_family', observed=False, has_base=True)
    assert ''.join(line['text'] for line in lines) == text
    assert not any(line['changed'] for line in lines)


def test_epoch_axis_and_unobserved_plan_have_short_labels():
    common = {'execution_status': 'completed', 'observed': True, 'axis': '학습 방식 변경'}
    assert brief_change({**common, 'axis_id': 'training:epoch_budget'}) == '에포크 조정'
    assert brief_change({**common, 'axis_id': 'preprocessing:temporal_median_filter',
                         'observed': False, 'execution_status': 'not_executed'}) == '계획 · 중앙값 필터 조정'


@pytest.fixture
def documents(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(tmp_path))
    experiment = tmp_path / 'experiments/example'
    for trial, base, lr in [('trial_001', None, .001), ('trial_002', 'trial_001', .002)]:
        folder = experiment / trial
        (folder / 'internal').mkdir(parents=True)
        (folder / 'user_view').mkdir()
        plan = {'trial_id': trial, 'code_base_trial_id': base, 'source_trial_id': base,
                'primary_change_axis': 'model_hyperparameters:learning_rate'}
        (folder / 'demo_experiment_plan.json').write_text(json.dumps(plan), encoding='utf-8')
        (folder / 'internal/planned_code_base.json').write_text(json.dumps({'code_base_trial_id': base}), encoding='utf-8')
        (folder / 'internal/execution_observation.json').write_text(json.dumps({'status': 'completed', 'tasks': [
            {'status': 'completed', 'observed': {'role': 'training', 'learning_rate': lr}}]}), encoding='utf-8')
        for filename in ['01_plan.ko.md', '02_pipeline_structure.ko.md', '03_scores.ko.md']:
            (folder / 'user_view' / filename).write_text('# 문서\n## 이번 회차 변경\n- 학습률: '+str(lr)+'\n', encoding='utf-8')
    return tmp_path, experiment


def test_artifact_view_keeps_original_files_and_adds_measured_structure_lead(documents):
    root, experiment = documents
    path = experiment / 'trial_002/user_view/02_pipeline_structure.ko.md'
    before = path.read_bytes()
    payload = {'path': path.relative_to(root).as_posix(), 'content': path.read_text(encoding='utf-8')}
    view = artifact_view(payload)
    assert view['notice'] == NOTICE
    assert view['lead'] == '학습률 0.001 → 0.002'
    assert view['code_base_trial_id'] == 'trial_001'
    assert ''.join(line['text'] for line in view['lines']) == payload['content']
    assert path.read_bytes() == before


def test_scores_and_other_documents_keep_plain_view(documents):
    root, experiment = documents
    path = experiment / 'trial_002/user_view/03_scores.ko.md'
    assert artifact_view({'path': path.relative_to(root).as_posix(), 'content': 'score .9'}) is None
    assert artifact_view({'path': 'paper_review/a/01_plan.ko.md', 'content': 'paper'}) is None


def test_archived_artifacts_used_by_completed_trial_buttons_are_annotated(documents):
    root, experiment = documents
    for trial in ['trial_001', 'trial_002']:
        shutil.copytree(experiment / trial / 'user_view', root / 'runs/example' / trial)
    for filename in ['01_plan.ko.md', '02_pipeline_structure.ko.md']:
        path = root / 'runs/example/trial_002' / filename
        original = path.read_bytes()
        payload = {'path': path.relative_to(root).as_posix(), 'content': path.read_text(encoding='utf-8')}
        view = artifact_view(payload)
        assert view is not None and view['code_base_trial_id'] == 'trial_001'
        assert ''.join(line['text'] for line in view['lines']) == payload['content']
        assert path.read_bytes() == original
        if filename.startswith('02'):
            assert view['lead'] == '학습률 0.001 → 0.002'


def test_desktop_artifact_endpoint_retains_capability_and_content(documents):
    from research_agent.desktop_app import create_server
    root, experiment = documents
    path = experiment / 'trial_002/user_view/01_plan.ko.md'
    with create_server() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        try:
            url = '/api/artifact?' + urlencode({'path': path.relative_to(root).as_posix()})
            client.request('GET', url)
            response = client.getresponse(); response.read()
            assert response.status == 403
            cookie = { 'Cookie': server.cookie_name + '=' + server.access_token }
            client.request('GET', url, headers=cookie)
            response = client.getresponse(); payload = json.loads(response.read())
            assert response.status == 200 and payload['ok']
            assert payload['content'] == path.read_text(encoding='utf-8')
            assert payload['change_view']['notice'] == NOTICE
            assert any(line['changed'] for line in payload['change_view']['lines'])
            client.request('GET', '/api/artifact?' + urlencode({'path': '../outside'}), headers=cookie)
            response = client.getresponse(); response.read()
            assert response.status == 400
        finally:
            client.close(); server.shutdown(); thread.join(timeout=3)


def test_renderer_uses_text_nodes_not_untrusted_html():
    js = Path('research_agent/assets/desktop/settings.js').read_text(encoding='utf-8')
    renderer = js.split('// Document emphasis is a view over immutable text')[1]
    assert 'innerHTML' not in renderer
    assert 'changed.textContent = line.text' in renderer
    assert 'document.createTextNode(line.text)' in renderer
