"""Regression for a reported bug: the class-comparison and model-compute
panels did not appear after the first trial completed without a full page
reload, because decorate_personal_page only created their container <div>s
when render_class_comparison/render_model_compute already had content. The
live dashboard poll (updateExecutionDashboard in web_app.py) injects content
into those containers by id -- it cannot create an element that was never
there. The fix mounts both containers unconditionally, empty or not."""

from bs4 import BeautifulSoup

from research_agent.desktop_view import decorate_personal_page
from research_agent.personal_experiment import FIELDS, build_first_plan, save_registration


def _register(root, monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT', str(root / 'app'))
    monkeypatch.setenv('RESEARCH_AGENT_RUNTIME_DIR', str(root / 'runtime'))
    source = root / 'initial.csv'
    source.write_text('x,label\n1,0\n2,1\n3,0\n4,1\n')
    values = dict.fromkeys(FIELDS, '')
    values.update(title='합성 실험', goal='ST-GCN', success_criteria='Macro F1',
                  task_type='classification', metric='Macro F1', direction='maximize', data_type='table',
                  data_path=str(source), data_description='합성 테스트 데이터', sample_unit='one row',
                  label='label', split='fixed split')
    return save_registration(values, build_first_plan(values), confirm=True)


def _page(experiment):
    return BeautifulSoup(f'''
      <html><head></head><body>
        <div class="dashboard-actions"></div>
        <input id="current-competition" value="{experiment}">
        <div id="trial-list-panel"></div>
      </body></html>
    ''', 'html.parser')


def test_both_containers_are_mounted_before_any_trial_has_run(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp('panels')
    experiment = _register(root, monkeypatch)
    soup = _page(experiment)

    decorate_personal_page(soup)

    comparison = soup.select('#class-comparison-container')
    compute = soup.select('#model-compute-container')
    assert len(comparison) == 1, '비교 패널 컨테이너가 처음부터 페이지에 있어야 실시간 갱신이 내용을 채울 수 있음'
    assert len(compute) == 1, '연산량 패널 컨테이너가 처음부터 페이지에 있어야 실시간 갱신이 내용을 채울 수 있음'
    # Empty before any trial exists -- no fabricated content.
    assert comparison[0].get_text(strip=True) == ''
    assert compute[0].get_text(strip=True) == ''


def test_model_compute_container_id_is_not_duplicated_by_its_inner_section(tmp_path_factory, monkeypatch):
    """render_model_compute's own <section id="..."> used to default to the
    exact same id as the outer mount div -- two elements sharing one id,
    which makes getElementById ambiguous. They must differ."""
    root = tmp_path_factory.mktemp('panels_dup')
    experiment = _register(root, monkeypatch)
    soup = _page(experiment)

    decorate_personal_page(soup)

    assert len(soup.select('[id="model-compute-container"]')) == 1


def test_toolbar_has_no_duplicate_chat_button(tmp_path_factory,monkeypatch):
    root=tmp_path_factory.mktemp('chat_button')
    experiment=_register(root,monkeypatch)
    soup=_page(experiment)
    soup.body.append(soup.new_tag('section',id='chat-widget'))
    decorate_personal_page(soup)
    assert not soup.select_one('.dashboard-actions #personal-chat-button')
    assert len(soup.select('#chat-widget'))==1
