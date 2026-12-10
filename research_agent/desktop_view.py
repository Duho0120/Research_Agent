"""Personal-workspace presentation, deliberately separate from web templates."""
import json
from html import escape
from urllib.parse import urlencode


KNOWLEDGE_PAGE_CSS = """
body.knowledge-page { margin:0; background:#f5f6f8; color:#20262d; font:14px/1.55 'Segoe UI','Malgun Gothic',sans-serif; }
.knowledge-shell { max-width:74rem; margin:auto; padding:24px clamp(16px,4vw,40px) 48px; }
.knowledge-toolbar,.knowledge-scopes { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
.knowledge-toolbar { margin-bottom:16px; }
.knowledge-toolbar a,.knowledge-scopes a { border:1px solid #dbe2e5; border-radius:7px; padding:6px 11px; background:#fff; color:#36505a; text-decoration:none; }
.knowledge-toolbar a:hover,.knowledge-scopes a:hover { border-color:#087f69; color:#087f69; }
.knowledge-scopes a[aria-current="page"] { background:#e1f3ed; border-color:#91cebd; color:#075f50; font-weight:650; }
.knowledge-hero,.knowledge-card { background:#fff; border:1px solid #e0e5e9; border-radius:12px; padding:clamp(16px,3vw,24px); }
.knowledge-hero { margin-bottom:16px; }
.knowledge-hero h1 { margin:0; font-size:clamp(24px,4vw,32px); line-height:1.25; }
.knowledge-context { margin:5px 0 0; color:#52606c; overflow-wrap:anywhere; }
.knowledge-scopes { margin-top:16px; }
.knowledge-facts { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:8px; margin:16px 0 0; }
.knowledge-facts div { border-radius:7px; background:#f2f7f6; padding:9px 12px; }
.knowledge-facts dt { font-size:12px; color:#52606c; }
.knowledge-facts dd { margin:2px 0 0; font-size:15px; font-weight:650; }
.knowledge-card { margin:0 0 12px; }
.knowledge-card h2 { margin:0 0 8px; font-size:17px; }
.knowledge-card p:last-child { margin-bottom:0; }
.knowledge-card .knowledge-empty { color:#52606c; background:#f5f7f8; border-radius:7px; padding:12px; }
.knowledge-card a { color:#08705e; }
.knowledge-card pre { white-space:pre-wrap; overflow-wrap:anywhere; background:#f2f6f7; padding:14px; border-radius:7px; }
.knowledge-card form { margin:10px 0; }
.knowledge-card button { border:1px solid #08705e; background:#08705e; color:#fff; border-radius:7px; padding:8px 12px; font:inherit; cursor:pointer; }
.knowledge-page :focus-visible { outline:2px solid #087f69; outline-offset:3px; }
.knowledge-graph-content { min-width:0; }
.knowledge-graph-content details > summary { cursor:pointer; }
"""


def knowledge_topic(competition):
    from .cli_app import _filesystem_topic

    return str(_filesystem_topic(competition) or competition)


def render_personal_catalog(experiments, message="", *, kind="all", draft=None):
    from .web_app import new_experiment_panel, notice, page
    from .personal_experiment import load_registration

    cards = []
    options = []
    for row in experiments:
        slug = str(row["competition"])
        title = escape(str(row.get("topic") or slug))
        href = escape("/?" + urlencode({"competition": slug}))
        options.append(f'<option value="{escape(slug)}">{title}</option>')
        personal = row.get("platform") == "local_research"
        if (kind == "personal" and not personal) or (kind == "competitions" and personal):
            continue
        metric = escape(str(row.get("metric") or "평가 지표 미설정"))
        platform = "개인 실험" if row.get("platform") == "local_research" else escape(str(row.get("platform") or "로컬"))
        plan = load_registration(slug) if personal else None
        if plan and plan["status"] == "draft":
            href = escape("/experiments?" + urlencode({"resume": slug}))
        status = " · 작성 중" if plan and plan["status"] == "draft" else ""
        cards.append(f'<a class="personal-catalog-card" href="{href}"><strong>{title}</strong>'
                     f'<small>{platform} · {metric}{status}</small></a>')
    filters = "".join(f'<a href="/experiments?kind={value}" {"aria-current=page" if kind == value else ""}>{label}</a>'
                      for value, label in [("all", "전체"), ("personal", "개인 실험"), ("competitions", "대회")])
    body = f"""
    <main class="catalog-v2-shell" data-personal-catalog>
      <aside class="catalog-v2-sidebar"></aside>
      <section class="catalog-v2-main">
        <div class="catalog-v2-content">
          <select id="dashboard-experiment" hidden>{''.join(options)}</select>
          <div class="personal-catalog-toolbar"><h1>실험 목록</h1>
            <button type="button" data-open-modal="new-experiment-modal">새 실험 등록</button></div>
          {notice(message)}
          <nav class="personal-catalog-filters" aria-label="실험 유형 필터">{filters}</nav>
          <div class="personal-catalog-grid">{''.join(cards) or '<p>등록된 실험이 없습니다.</p>'}</div>
          <div class="modal-backdrop" id="new-experiment-modal" {'' if draft else 'hidden'}>
            <section class="modal modal-large" role="dialog" aria-modal="true" aria-labelledby="registration-heading">
              <div class="modal-head"><h2 id="registration-heading">새 실험 등록</h2>
                <button type="button" data-close-modal aria-label="닫기">×</button></div>
              <div class="personal-catalog-registration">{new_experiment_panel()}</div>
              <script type="application/json" id="personal-registration-resume">{json.dumps(draft, ensure_ascii=True).replace('<', chr(92) + 'u003c')}</script>
            </section></div>
        </div>
      </section>
    </main>
    """
    return page(title="실험 목록", body=body)


def personal_registration_form(values, experiment_id=""):
    from .personal_experiment import DATA_TYPES, TASK_TYPES
    from uuid import uuid4

    experiment_id = experiment_id or f"personal-{uuid4().hex}"

    def field(name, label, example="", *, multiline=False, required=False, css=""):
        attributes = (f'id="personal-{name}" name="{name}" placeholder="{escape(example)}"'
                      + (" required" if required else ""))
        value = escape(values.get(name, ""))
        control = f'<textarea {attributes}>{value}</textarea>' if multiline else f'<input {attributes} value="{value}">'
        return f'<div class="field {css}"><label for="personal-{name}">{label}</label>{control}</div>'

    def select(name, label, options):
        choices = ['<option value="">선택</option>']
        for key, text in options.items():
            selected = " selected" if values.get(name) == key else ""
            choices.append(f'<option value="{key}"{selected}>{text}</option>')
        return f'<div class="field"><label for="personal-{name}">{label}</label><select id="personal-{name}" name="{name}">{"".join(choices)}</select></div>'

    from .evaluation_settings import editor_fields
    return f'''
      <form class="stack personal-registration" method="post" action="/_desktop/personal-experiment">
        <input type="hidden" name="experiment_id" value="{escape(experiment_id)}">
        <input type="hidden" name="input_revision" value="{escape(str(values.get('_input_revision', 0)))}">
        {field("title", "실험 이름", required=True)}
        {field("goal", "목표", "예: 일별 매출과 요일을 사용해 다음 주 판매량을 예측한다.", multiline=True, required=True)}
        {select("task_type", "과제 유형", TASK_TYPES)}
        {field("success_criteria", "현재 성공 기준", "예: 동일한 마지막 7일 검증 구간에서 기준 모델보다 MAE를 줄인다.", multiline=True)}
        <div class="grid two">{field("metric", "주 평가 지표", "예: MAE, Macro F1")}{select("direction", "개선 방향", {"minimize": "낮을수록 좋음", "maximize": "높을수록 좋음"})}</div>
        {editor_fields(values)}
        {select("data_type", "데이터 유형", DATA_TYPES)}
        {field("data_description", "데이터셋 설명", "무엇을 수집했고 모델이 어떤 입력을 사용하나요?", multiline=True)}
        {field("data_path", "로컬 데이터 파일 또는 폴더 경로 (선택)")}
        {personal_upload_widget('data_path', 'registration')}
        {field("sample_unit", "샘플 하나의 단위", "예: 고객별 하루 매출, 이미지 한 장, 3초 오디오 클립")}
        {field("label", "예측 대상과 정답 위치", "예: sales 열, 파일명과 labels.csv의 연결")}
        {field("split", "학습·검증 분할", "예: 시간순으로 나누고 마지막 7일을 검증에 고정")}
        {field("grouping", "같은 개체·화자·세션을 묶는 기준", "예: speaker_id가 같은 클립은 같은 분할에 배치", css="personal-media-field")}
        {field("code_path", "기존 파이프라인 파일 또는 폴더 경로 (선택)")}
        {field("code_reference", "재현할 코드 설정 (기존 코드가 있는 경우)", "실행 파일·명령, 전처리, 모델 설정과 평가 방식", multiline=True)}
        <p class="personal-autosave-status" role="status" aria-live="polite">{'초안 저장됨' if int(values.get('_input_revision', 0)) else '입력하면 자동 저장됩니다.'}</p>
        <div class="personal-preview-status" role="status" aria-live="polite"></div>
        <div><button name="action" value="preview">등록 내용 확인</button></div>
      </form>'''


def personal_upload_widget(path_field, context):
    return f'''<div data-personal-upload data-path-field="{path_field}" data-upload-context="{context}">
      <label>데이터 파일 첨부</label>
      <p class="hint">파일을 드래그하거나 클릭해 선택하세요. ZIP은 폴더 구조를 유지해 자동으로 압축을 풉니다. 첨부한 파일은 실험 폴더에 복사해 저장합니다.</p>
      <div class="upload-drop-zone" tabindex="0" role="button" aria-label="데이터 파일 선택" data-personal-drop-zone>
        <span>여기에 CSV·ZIP 파일 등을 놓거나 클릭해서 선택하세요.</span>
        <input type="file" multiple hidden data-personal-file-input>
      </div>
      <ul class="upload-file-list" data-personal-upload-files></ul>
      <div data-personal-upload-status role="status" aria-live="polite"></div>
      <button type="button" class="secondary" data-personal-upload-retry hidden>첨부 다시 시도</button>
    </div>'''


def render_personal_registration(values, *, experiment_id="", plan=None, error="", saved=False,
                                 datasets=(), followup=None, allow_baseline=True, dataset_form=None, dataset_error="",
                                 settings_history=(), settings_plan=None, settings_target="", settings_form=None, settings_error="",
                                 data_revision=0, plan_status=None, environment=None):
    from .personal_experiment import DATA_TYPES, TASK_TYPES
    from .web_app import page

    summary = ""
    if plan:
        plan_values = settings_history[-1]['settings'] if settings_history else plan["registration"]
        direction = {"minimize": "낮을수록 좋음", "maximize": "높을수록 좋음"}.get(plan_values["direction"], "미정")
        rows = [
            ("목표", plan_values["goal"]), ("현재 성공 기준", plan_values["success_criteria"]),
            ("과제 유형", TASK_TYPES.get(plan_values.get("task_type"), "미정")),
            ("주 평가 지표", f'{plan_values["metric"] or "미정"} · {direction}'),
            ("데이터 유형", DATA_TYPES.get(plan_values["data_type"], "미정")), ("데이터셋", plan_values["data_description"]),
            ("샘플 단위", plan_values["sample_unit"]), ("정답", plan_values["label"]),
            ("검증 분할", plan_values["split"]), ("그룹 기준", plan_values["grouping"]),
            ("기준 파이프라인", plan["baseline"]), ("재현할 코드 설정", plan_values["code_reference"]),
        ]
        for label, inventory in [("데이터 경로에서 확인", plan["data_inventory"]), ("코드 경로에서 확인", plan["code_inventory"])]:
            for key, heading in [("entries", label), ("columns", "컬럼 후보"), ("python_candidates", "코드 파일 후보"), ("symbols", "코드에서 읽은 함수·클래스")]:
                if inventory.get(key):
                    rows.append((heading, ", ".join(inventory[key])))
        content = "".join(f"<dt>{label}</dt><dd>{escape(value)}</dd>" for label, value in rows if value)
        pending = "".join(f"<li>{escape(question)}</li>" for question in plan["pending"])
        status = ("계획 확정됨" if plan.get("status") == "planned" else "초안 저장됨") if saved else ("초안 저장됨 · 검토" if experiment_id else "저장 전 검토")
        summary = f'''<section><h2>등록 내용과 기준 회차 계획 · {status}</h2><dl class="personal-plan-summary">{content}</dl>
            {f'<h3>확인할 항목</h3><ul>{pending}</ul>' if pending else ''}</section>'''
    editing = not saved or plan["status"] == "draft"
    editor = personal_registration_form(values, experiment_id) if editing else ""
    if plan and editing and not saved:
        fields = "".join(f'<textarea hidden name="{key}">{escape(value)}</textarea>' for key, value in values.items())
        confirm = '' if plan["pending"] else '<button name="action" value="confirm">등록</button>'
        summary += f'''<form method="post" action="/_desktop/personal-experiment" class="button-row">
            <input type="hidden" name="experiment_id" value="{escape(experiment_id)}">{fields}
            <button class="secondary" name="action" value="draft">초안 저장</button> {confirm}</form>'''
    dataset_section = _personal_dataset_section(
        experiment_id, datasets, followup, allow_baseline, dataset_form or {}, dataset_error, data_revision,
    ) if saved else ""
    settings_section = _personal_settings_section(
        experiment_id, settings_history, settings_plan, settings_target, settings_form or {}, settings_error, environment or {},
    ) if settings_history else ""
    update = ''
    if saved and plan['status'] == 'planned':
        status = plan_status or {}
        update = f'''<section class="personal-plan-status" data-plan-status data-experiment="{escape(experiment_id)}" data-status="{escape(status.get('status') or '')}">
          <h2>다음 계획 반영 상태</h2><span class="personal-plan-spinner" aria-hidden="true"></span><p data-plan-message role="status">{escape(status.get('message') or '설정을 저장하면 데이터·실행 환경을 확인하고 다음 회차 계획을 갱신합니다.')}</p>
          <form method="post" action="/_desktop/personal-plan-refresh" data-plan-retry {'hidden' if status.get('status') != 'failed' else ''}>
            <input type="hidden" name="experiment_id" value="{escape(experiment_id)}"><button class="secondary">계획 갱신 다시 시도</button></form></section>'''
        summary = '<details class="personal-registration-summary"><summary>등록 내용 요약</summary>' + summary + '</details>'
    return page(title="개인 실험", body=f'''<main class="personal-plan-shell">
        <nav class="personal-settings-nav"><a href="/experiments">실험 목록</a>{f'<a href="/?{urlencode({"competition":experiment_id})}">대시보드로 돌아가기</a>' if saved else ''}</nav>
        <h1>{escape(values.get('title') or '개인 실험 등록')}</h1>
        {f'<p role="alert">{escape(error)}</p>' if error else ''}{update}
        {f'<section><h2>실험 설명</h2>{editor}</section>' if editor else ''}{settings_section}{dataset_section}{summary}</main>''')


def _personal_settings_section(experiment_id, history, plan, target, form, error, environment):
    from .environment_settings import render_environment_settings
    from .personal_experiment import EDITABLE_SETTINGS

    current = history[-1]
    revision = current["revision"]
    fields = []
    from .evaluation_settings import EXTRA_FIELDS, editor_fields
    for key, label in EDITABLE_SETTINGS.items():
        if key in EXTRA_FIELDS:
            continue
        value = (form.get(key) or [current["settings"].get(key, "")])[0]
        if key == "direction":
            options = "".join(f'<option value="{k}"{" selected" if value == k else ""}>{text}</option>'
                              for k, text in {"minimize": "낮을수록 좋음", "maximize": "높을수록 좋음"}.items())
            control = f'<select id="settings-{key}" name="{key}">{options}</select>'
        elif key == "metric":
            control = f'<input id="settings-{key}" name="{key}" value="{escape(value)}" required>'
        else:
            control = f'<textarea id="settings-{key}" name="{key}">{escape(value)}</textarea>'
        fields.append(f'<div class="field"><label for="settings-{key}">{label}</label>{control}</div>')

    hidden = (f'<input type="hidden" name="experiment_id" value="{escape(experiment_id)}">'
              f'<input type="hidden" name="expected_revision" value="{revision}">')
    note = (form.get("note") or [plan["note"] if plan else ""])[0]
    draft = ""
    if plan:
        changes = "".join(f'<li><strong>{EDITABLE_SETTINGS[change["field"]]}</strong>'
                          f'<div class="personal-dataset-note">이전 · {escape(change["before"] or "미설정")}</div>'
                          f'<div class="personal-dataset-note">변경 · {escape(change["after"] or "미설정")}</div></li>'
                          for change in plan["changes"])
        comparison = f'<p>비교 기준 · {int(plan["source_trial_id"].split("_")[1])}회차</p>' if plan["source_trial_id"] else ""
        evaluation = '<p>평가 조건이 바뀝니다. 점수 차이를 비교하기 전에 기준 회차에도 같은 평가 조건을 적용할 수 있는지 확인하세요.</p>' if plan["evaluation_changed"] and comparison else ""
        draft = f'''<h3>{int(target.split('_')[1])}회차 계획 변경 초안</h3>{comparison}
          {f'<ul>{changes}</ul>' if changes else ''}
          {f'<p class="personal-dataset-note">반영 메모 · {escape(plan["note"])}</p>' if plan['note'] else ''}
          {evaluation}'''
    restore = ""
    if revision:
        options = ['<option value="0">버전 0 · 최초 등록</option>']
        options.extend(f'<option value="{item["revision"]}">버전 {item["revision"]} · {escape(item["target_trial_id"])}</option>'
                       for item in history[1:-1])
        restore = f'''<details><summary>이전 설정 복원</summary>
          <form method="post" action="/_desktop/personal-settings" class="stack">{hidden}
            <label for="restore-personal-settings">복원할 버전</label>
            <select id="restore-personal-settings" name="restore_revision">{''.join(options)}</select>
            <div><button class="secondary">이 버전으로 복원</button></div>
          </form></details>'''
    return f'''<section id="personal-settings"><h2>목표·평가 기준 수정</h2>
      <p class="personal-apply-note">설정 버전 {revision} · {int(target.split('_')[1])}회차부터 반영 · 이전 회차의 조건과 결과는 보존됩니다.</p>
      <p data-plan-inline>변경을 저장하면 다음 회차 계획을 갱신합니다.</p>
      {f'<p role="alert">{escape(error)}</p>' if error else ''}{draft}
        <form method="post" action="/_desktop/personal-settings" class="stack" data-settings-editor>{hidden}{''.join(fields)}{editor_fields({**current['settings'], **{k:v[0] for k,v in form.items() if v}})}
          <label for="personal-settings-note">다음 회차에 반영할 메모 (선택)</label>
          <textarea id="personal-settings-note" name="note" placeholder="예: 병상 이탈 Recall이 하락하면 기준 회차로 승격하기 전에 원인을 검토한다.">{escape(note)}</textarea>
          <details><summary>고급 실행 환경 설정</summary><label for="personal-runtime-python">학습용 Python 경로</label>
            <input id="personal-runtime-python" name="python" value="{escape(environment.get('python') or '')}" placeholder="기존 학습 환경을 재사용합니다"></details>
          <div class="personal-editor-save"><button>변경 저장 · 다음 계획 갱신</button><span data-editor-status role="status"></span>
            <a data-plan-dashboard href="/?{urlencode({'competition':experiment_id})}">대시보드에서 계획 확인</a></div>
        </form>
      {restore}</section>{render_environment_settings(experiment_id)}'''


def _personal_dataset_section(experiment_id, datasets, followup, allow_baseline, form, error, data_revision):
    from .personal_experiment import DATASET_SCOPES

    entries = ''
    for item in datasets:
        edited = {'name':item['name'], 'path':item['local_path'], 'description':item['description']}
        editing_error = form.get('dataset_id') == item['id'] and bool(error)
        if editing_error:
            edited.update({key:form[key] for key in edited if key in form})
        hidden = f'<input type="hidden" name="experiment_id" value="{escape(experiment_id)}"><input type="hidden" name="dataset_id" value="{escape(item["id"])}"><input type="hidden" name="data_revision" value="{data_revision}">'
        entries += f'''<article class="personal-dataset-card"><h3>{escape(item['name'])}</h3>
          <p class="personal-dataset-note">{escape(item['description'])}</p>
          <details {'open' if editing_error else ''}><summary>설명 수정 · 데이터 교체</summary><form class="stack" method="post" action="/_desktop/personal-dataset">{hidden}
            <label>데이터 이름<input name="name" value="{escape(edited['name'])}" required></label>
            <label>파일 또는 폴더 경로<input name="path" value="{escape(edited['path'])}" required></label>
            {personal_upload_widget('path', 'dataset')}
            <label>데이터 설명<textarea name="description" required>{escape(edited['description'])}</textarea></label>
            <button name="dataset_action" value="update">수정 저장 · 다음 회차에 반영</button></form></details>
          <form method="post" action="/_desktop/personal-dataset" data-dataset-exclude>{hidden}
            <button name="dataset_action" value="exclude" class="secondary">다음 회차에서 제외</button></form>
          <small>교체·제외해도 원본 파일과 이전 회차 입력은 보존됩니다.</small></article>'''
    if form.get('dataset_id'):
        form = {}
    selected = form.get("scope", "followup")
    options = "".join(
        f'<option value="{scope}"{" selected" if selected == scope else ""}>{label}</option>'
        for scope, label in DATASET_SCOPES.items() if scope != "baseline" or allow_baseline
    )
    followup_html = ""
    if followup:
        changes = "".join(
            f'<li><strong>{escape(change["name"])}</strong>'
            f'<div class="personal-dataset-note">{escape(change["description"])}</div>'
            f'<div>{escape(change["hypothesis"])}</div></li>' for change in followup["changes"]
        )
        direction = {"minimize": "낮을수록 좋음", "maximize": "높을수록 좋음"}.get(followup["direction"], "미정")
        followup_html = f'''<section><h2>다음 회차 계획 초안</h2>
          <dl class="personal-plan-summary">
            <dt>비교 기준</dt><dd>{escape(followup['comparison_trial_id'])}</dd>
            <dt>평가 지표</dt><dd>{escape(followup['metric'] or '미정')} · {direction}</dd>
            <dt>검증 분할</dt><dd>{escape(followup['split'] or '미정')}</dd>
            <dt>그룹 기준</dt><dd>{escape(followup['grouping'] or '미정')}</dd>
          </dl><h3>검토할 데이터와 변경점</h3><ul>{changes}</ul>
          <p>추가 데이터가 기존 샘플과 어떻게 연결되는지 확인한 뒤, 기존 지표와 검증 분할을 유지해 비교합니다. 일부 샘플에만 추가 데이터가 있다면 양쪽을 같은 샘플 범위에서 다시 평가합니다.</p>
        </section>'''
    return f'''<section id="personal-datasets"><h2>데이터 관리</h2>
      <p>다음 회차에 사용할 데이터를 추가하거나 교체·제외할 수 있습니다.</p>
      <p data-plan-inline>변경을 저장하면 다음 회차 계획을 갱신합니다.</p>
      {entries or '<p>다음 회차에 사용할 데이터가 없습니다. 아래에서 추가하세요.</p>'}
      {f'<p role="alert">{escape(error)}</p>' if error else ''}
      <form class="stack" method="post" action="/_desktop/personal-dataset">
        <input type="hidden" name="experiment_id" value="{escape(experiment_id)}">
        <label for="personal-dataset-name">데이터 이름</label>
        <input required id="personal-dataset-name" name="name" value="{escape(form.get('name', ''))}" placeholder="예: 관절 좌표, ROI 태깅">
        <label for="personal-dataset-path">로컬 파일 또는 폴더 경로</label>
        <input required id="personal-dataset-path" name="path" value="{escape(form.get('path', ''))}">
        {personal_upload_widget('path', 'dataset')}
        <label for="personal-dataset-description">데이터 설명과 활용 방법</label>
        <textarea required id="personal-dataset-description" name="description" placeholder="무엇을 담고 있나요? 어떤 ID로 기존 데이터와 연결하고, 다음 실험에서 어떻게 쓸까요?">{escape(form.get('description', ''))}</textarea>
        <label for="personal-dataset-scope">적용할 회차</label>
        <select id="personal-dataset-scope" name="scope">{options}</select>
        <div><button>데이터 추가 · 다음 계획 갱신</button></div>
        <a data-plan-dashboard href="/?{urlencode({'competition':experiment_id})}">대시보드에서 계획 확인</a>
      </form></section>{followup_html}'''


DESKTOP_CSS = r"""
body.personal-workspace { --accent:#087f69; --accent-2:#39424b; --ink:#20262d; --muted:#747d89; --line:#e4e7ec; --bg:#f5f6f8; --panel:#fff; background:var(--bg); color:var(--ink); font-family:'Segoe UI','Malgun Gothic',sans-serif; font-size:13px; letter-spacing:0; }
body.personal-workspace * { letter-spacing:0; }
.personal-workspace .catalog-v2-shell { display:grid; grid-template-columns:232px minmax(0,1fr); min-height:100vh; max-width:none; margin:0; }
.personal-workspace .catalog-v2-sidebar { position:sticky; top:0; width:auto; height:100vh; display:flex; flex-direction:column; justify-content:flex-start; align-items:stretch; padding:0; gap:0; background:#1d2228; border:0; color:#d2d7de; }
.personal-brand { display:flex; align-items:center; gap:11px; padding:27px 20px 24px; color:#fff; }
.personal-brand img { width:36px; height:36px; flex:none; border-radius:8px; }
.personal-brand strong { font-size:16px; font-weight:650; }
.personal-brand small { display:block; margin-top:4px; font-size:10px; color:#9da7b3; }
.personal-workspace .catalog-v2-sidebar .personal-nav { display:grid; width:auto; gap:4px; padding:0 12px; }
.personal-workspace .catalog-v2-sidebar nav a { display:flex; align-items:center; justify-content:flex-start; min-height:42px; gap:11px; padding:10px 12px; border-radius:6px; font-size:12px; color:#b8c0ca; }
.personal-workspace .catalog-v2-sidebar nav a svg { flex:none; }
.personal-workspace .catalog-v2-sidebar nav a.active { background:#2c343c; color:#effff9; }
.personal-workspace .catalog-v2-sidebar nav a.active svg { color:#65d8b3; }
.personal-section-label { display:flex; align-items:center; justify-content:space-between; margin:28px 24px 12px; font-size:10px; font-weight:600; color:#8894a1; }
.personal-section-label span { font-size:10px; color:#ccd4dc; }
.personal-experiments { overflow:auto; padding:0 12px 12px; flex:1; }
.personal-experiment { display:flex; align-items:center; gap:10px; padding:11px 12px; margin-bottom:3px; border-radius:6px; color:#aeb9c5; min-width:0; font-size:12px; line-height:1.4; }
.personal-experiment:hover { background:#272f37; color:#fff; }
.personal-experiment.active { color:#e2fff4; background:#263d36; box-shadow:inset 2px 0 #65d8b3; }
.personal-experiment svg { width:15px; height:15px; flex:0 0 auto; opacity:.8; }
.personal-catalog-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr)); gap:12px; margin:18px 0; }
.personal-catalog-card { display:grid; gap:8px; padding:18px; background:var(--panel); color:var(--ink); border:1px solid var(--line); border-radius:8px; text-decoration:none; }
.personal-catalog-card:hover,.personal-catalog-card:focus-visible { border-color:var(--accent); color:var(--accent); }
.personal-catalog-card strong { font-size:15px; }
.personal-catalog-card small { color:var(--muted); }
.personal-catalog-registration { max-width:42rem; padding:14px 18px; border:1px solid var(--line); border-radius:8px; background:var(--panel); }
.personal-catalog-registration summary { cursor:pointer; font-weight:650; }
.personal-catalog-toolbar { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:16px; }
.personal-catalog-toolbar button { background:#087f69; color:white; border:0; border-radius:7px; padding:11px 18px; font-weight:600; }
.personal-catalog-filters { display:flex; gap:10px; margin-bottom:16px; }
.personal-catalog-filters a { padding:7px 12px; border-radius:6px; color:var(--ink); }
.personal-catalog-filters a[aria-current=page] { background:#e1f3ed; color:#075f50; font-weight:600; }
.personal-preview-status { display:flex; align-items:center; gap:12px; }
.personal-preview-status:empty { display:none; }
[data-registration-review] section, [data-registration-completion] { padding:16px; margin:12px 0; border:1px solid var(--line); border-radius:8px; }
[data-registration-completion][hidden] { display:none !important; }
[data-registration-completion] a { margin-right:16px; }
[data-registration-personal][hidden], [data-registration-competition][hidden] { display:none !important; }
.personal-plan-shell { max-width:52rem; margin:0 auto; padding:24px; }
.personal-plan-shell section { padding:18px; margin-bottom:16px; border:1px solid var(--line); border-radius:8px; background:var(--panel); }
.personal-plan-summary { display:grid; grid-template-columns:minmax(8rem, 1fr) 3fr; gap:8px 16px; }
.personal-plan-summary dt { font-weight:600; }
.personal-plan-summary dd { margin:0; white-space:pre-wrap; overflow-wrap:anywhere; }
.personal-dataset-note { white-space:pre-wrap; overflow-wrap:anywhere; }
.personal-registration:not(:has(option[value=image]:checked, option[value=audio]:checked)) .personal-media-field { display:none; }
.personal-experiment span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.personal-sidebar-footer { display:flex; align-items:center; gap:10px; margin:12px 20px 20px; padding-top:19px; border-top:1px solid #353d46; font-size:11px; color:#b9c3cc; }
.personal-sidebar-footer .personal-local-mark { width:7px; height:7px; border-radius:2px; background:#65d8b3; }
.personal-sidebar-footer small { display:block; margin-top:3px; color:#7f8c98; font-size:10px; }
.personal-workspace .catalog-v2-main { min-width:0; background:#f5f6f8; }
.personal-workspace .catalog-v2-header { display:flex; min-height:72px; padding:14px 28px; gap:12px; border-bottom:1px solid var(--line); background:#fff; align-items:center; }
.personal-workspace .catalog-v2-brand { font-size:12px; color:#919aa5; gap:8px; flex-shrink:0; }
.personal-workspace .catalog-v2-brand strong { font-size:12px; font-weight:500; }
.personal-workspace .catalog-v2-brand>span { display:none; }
.personal-workspace .dashboard-actions { flex:1; align-items:center; justify-content:flex-end; gap:7px; }
.personal-workspace button,.personal-workspace .dashboard-actions a { display:inline-flex; justify-content:center; align-items:center; gap:7px; min-height:34px; border-radius:5px; font-family:inherit; font-size:12px; font-weight:600; padding:7px 11px; box-shadow:none; }
.personal-workspace button { background:#087f69; border:1px solid #087f69; color:#fff; }
.personal-workspace button:hover { background:#066b59; border-color:#066b59; }
.personal-workspace button.secondary { background:#fff; border-color:#dfe4e9; color:#47515d; }
.personal-workspace button.secondary:hover { background:#f4f6f8; }
.personal-workspace button.danger { color:#bd4b55; border-color:#eadadd; background:#fff; }
.personal-workspace button:disabled { opacity:.45; cursor:not-allowed; }
.personal-workspace .desktop-icon-only { width:34px; min-width:34px; height:34px; padding:7px; }
.desktop-icon-only>span.desktop-command-label { display:none; }
.personal-workspace .dashboard-desktop-utilities { display:contents; }
.personal-workspace .dashboard-mobile-utilities,.personal-workspace .tutorial-help-link { display:none; }
.personal-workspace .catalog-v2-content { max-width:1600px; width:100%; padding:29px 30px 36px; margin:0 auto; }
.personal-workspace .start-request-notice:not([hidden]) { display:flex; align-items:center; gap:13px; padding:10px 15px; background:#eef9f5; border-color:#b4dfd2; color:#12564c; }
.personal-run-core { position:relative; display:block; flex:0 0 38px; width:38px; height:38px; }
.personal-run-core[hidden] { display:none; }
.personal-run-core::before { content:""; position:absolute; inset:6px; border-radius:50%; background:radial-gradient(circle,#a4e5d7,#e0f5ee 78%); }
.personal-run-core span { position:absolute; inset:0; border:1.5px solid #087567; border-left-color:transparent; border-bottom-color:transparent; border-radius:50%; animation:personal-run-orbit 2.1s linear infinite; }
.personal-run-core span:nth-child(2) { inset:5px; border-color:transparent transparent #4d9e91 #4d9e91; animation-duration:2.7s; animation-direction:reverse; }
.personal-run-core span:nth-child(3) { inset:10px; border-color:#087567 transparent transparent; animation-duration:1.6s; }
.personal-run-copy strong,.personal-run-copy small { display:block; }
.personal-run-copy small { margin-top:2px; color:#356c61; font-size:12px; }
@keyframes personal-run-orbit { to { transform:rotate(1turn); } }
@media(prefers-reduced-motion:reduce) { .personal-run-core span { animation:none; } }
.personal-workspace .dashboard-v2-title { margin:0 0 25px; gap:16px; display:flex; align-items:flex-end; }
.personal-workspace .dashboard-v2-title>div { width:100%; }
.personal-workspace .dashboard-v2-title .eyebrow { font-size:10px; font-weight:600; color:#8b95a2; margin-bottom:9px; }
.personal-workspace .dashboard-v2-title h1 { font-size:25px; font-weight:650; color:#20272f; line-height:1.35; }
.personal-workspace .dashboard-v2-title .subtitle { color:#7c8692; font-size:12px; line-height:1.6; margin-top:6px; overflow-wrap:anywhere; }
.personal-workspace .dashboard-v2-title .competition-page-link { display:inline-flex; margin-top:9px; font-size:11px; color:#087f69; }
.personal-workspace .dashboard-v2-title form { display:none; }
.personal-workspace .summary-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:0; border-top:1px solid var(--line); border-bottom:1px solid var(--line); background:#fff; margin:0 0 26px; }
.personal-workspace .summary-grid .metric { min-width:0; min-height:112px; padding:20px 19px; border:0; border-right:1px solid var(--line); border-radius:0; box-shadow:none; background:transparent; }
.personal-workspace .summary-grid .metric:last-child { border-right:0; }
.personal-workspace .summary-grid .metric .label { display:flex; align-items:center; gap:7px; font-size:10px; color:#7e8896; font-weight:500; margin-bottom:13px; }
.personal-workspace .summary-grid .metric .label svg { width:13px; height:13px; color:#a0a9b4; }
.personal-workspace .summary-grid .metric .value { font-size:17px; font-weight:600; color:#26323c; line-height:1.5; overflow-wrap:anywhere; }
.personal-workspace .summary-grid .metric .value span { display:inline-block; margin-top:3px; font-size:10px; color:#818b98; font-weight:400; }
.personal-workspace .summary-grid .metric:first-child .value { color:#087f69; }
.personal-workspace .summary-grid .metric:nth-child(4) .value { color:#a16a16; }
.personal-workspace .summary-grid .metric:nth-child(2) { grid-column:auto; }
.personal-workspace .progress-panel { border:0; border-radius:0; background:transparent; padding:0 0 24px; margin:0; box-shadow:none; }
.personal-workspace h2 { font-size:14px; font-weight:650; color:#333d48; }
.personal-workspace .progress-panel h2 { display:flex; align-items:center; gap:8px; margin:0 0 12px; }
.personal-workspace .progress-panel pre { font-family:Consolas,'Malgun Gothic',monospace; font-size:11px; line-height:1.8; color:#bac8d5; background:#252c34; border:0; border-radius:6px; margin:0; padding:16px 18px; max-height:180px; overflow:auto; }
.personal-workspace .dashboard-content { display:block; background:transparent; }
.personal-workspace .panel { border:0; border-radius:0; padding:0; background:transparent; box-shadow:none; margin-bottom:26px; }
.personal-workspace .panel-head { padding:0; margin-bottom:13px; }
.personal-workspace .panel-head h2 { display:flex; gap:8px; align-items:center; margin:0; }
.personal-workspace .panel-head p { display:none; }
.personal-workspace .trial-table { background:#fff; font-size:11px; border:1px solid var(--line); border-collapse:collapse; min-width:0; width:100%; table-layout:fixed; }
.personal-workspace .trial-table col.trial-col-id { width:9%; }
.personal-workspace .trial-table col.trial-col-status { width:8%; }
.personal-workspace .trial-table col.trial-col-insight { width:5%; }
.personal-workspace .trial-table col.trial-col-source { width:8%; }
.personal-workspace .trial-table col.trial-col-score { width:7%; }
.personal-workspace .trial-table col.trial-col-axis { width:10%; }
.personal-workspace .trial-table col.trial-col-plan { width:10%; }
.personal-workspace .trial-table col.trial-col-best { width:5%; }
.personal-workspace .trial-table col.trial-col-submit { width:5%; }
.personal-workspace .trial-table col.trial-col-artifacts { width:21%; }
.personal-workspace .trial-table col.trial-col-detail { width:5%; }
.personal-workspace .trial-table th:nth-child(7),.personal-workspace .trial-table td:nth-child(7),
.personal-workspace .trial-table th:nth-child(8),.personal-workspace .trial-table td:nth-child(8),
.personal-workspace .trial-table col.trial-col-axis,.personal-workspace .trial-table col.trial-col-plan { display:none; }
.personal-workspace .trial-table .cell-tooltip { display:block; min-width:0; max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.personal-workspace .trial-table th { color:#7e8895; font-size:10px; font-weight:600; background:#fafbfc; padding:13px 12px; white-space:nowrap; }
.personal-workspace .trial-table td { padding:13px 12px; border-bottom:1px solid #edf0f3; vertical-align:middle; }
.personal-workspace .trial-table td { padding:12px 8px; overflow-wrap:anywhere; }
.personal-workspace .trial-table th { padding:13px 8px; }
.personal-workspace .trial-table td .artifact-links { display:flex; flex-wrap:wrap; gap:4px; }
.personal-workspace .trial-table td:last-child { text-align:center; }
.personal-workspace .trial-table .desktop-icon-only { min-width:27px; width:27px; padding:5px; }
.personal-workspace .trial-table tr:hover td { background:#f6faf8; }
.personal-workspace .trial-table button,.personal-workspace .trial-table a { font-size:10px; min-height:27px; border-radius:4px; padding:5px 8px; }
.personal-workspace .trial-table .icon-button { width:28px; }
.personal-workspace .trial-table td:first-child { font-weight:650; color:#374551; }
.personal-workspace .table-wrap { overflow:auto; width:100%; }
.personal-workspace .panel>details { padding:15px 0; border-top:1px solid var(--line); font-size:11px; color:#848e9a; }
.personal-workspace .chat-fab { right:24px; bottom:22px; width:48px; height:48px; min-width:48px; border-radius:12px; background:#087f69; border:0; font-size:12px; }
.personal-workspace .modal-backdrop { background:rgba(24,31,40,.42); backdrop-filter:blur(3px); }
.personal-workspace .modal { border-radius:8px; border:1px solid #e6e9ef; box-shadow:0 16px 60px rgba(18,26,36,.2); }
.personal-workspace .modal-head .eyebrow { display:none; }
.personal-workspace .modal-head h2 { font-size:18px; }
.personal-workspace .modal-head { padding-bottom:15px; border-bottom:1px solid var(--line); margin-bottom:18px; }
.personal-workspace .experiment-control-dialog .modal-head { padding:22px 24px; margin:0; }
.personal-workspace input,.personal-workspace select,.personal-workspace textarea { font-family:inherit; font-size:12px; border-radius:5px; border-color:#dce2e8; }
.personal-workspace input:focus,.personal-workspace select:focus,.personal-workspace textarea:focus { outline:2px solid #b1dece; outline-offset:1px; }
.personal-workspace .trial-count-control .trial-count-step { width:34px; height:21px; min-height:0; padding:0; border-radius:0; font-size:10px; }
.personal-workspace .trial-count-control input { height:42px; font-size:17px; text-align:left; border-radius:0; }
.personal-workspace .empty { font-size:12px; color:#9099a5; padding:18px 0; }
.personal-workspace svg.lucide { width:16px; height:16px; flex-shrink:0; stroke-width:1.8; }
@media(max-width:1190px) {
 .personal-workspace .catalog-v2-shell { grid-template-columns:196px minmax(0,1fr); }
 .personal-workspace .catalog-v2-header { padding:13px 18px; }
 .personal-workspace .catalog-v2-content { padding:24px 22px; }
 .personal-workspace .catalog-v2-brand { display:none; }
 .personal-workspace .summary-grid .metric { padding:17px 12px; }
 .personal-workspace .summary-grid .metric .value { font-size:15px; }
 .personal-workspace #experiment-feedback-button .desktop-command-label { display:none; }
 .personal-brand { padding:25px 16px; }
 .personal-brand strong { font-size:14px; }
 .personal-workspace .trial-table th:nth-child(7),.personal-workspace .trial-table td:nth-child(7),
 .personal-workspace .trial-table th:nth-child(8),.personal-workspace .trial-table td:nth-child(8),
 .personal-workspace .trial-table col.trial-col-axis,.personal-workspace .trial-table col.trial-col-plan { display:none; }
}
"""


DESKTOP_CSS += r'''
.personal-workspace .paper-dialog { width:min(1100px,96vw); max-height:92vh; overflow:auto; }
.personal-workspace .paper-dialog .modal-head p { margin:6px 0 0; color:#687a73; }
.personal-workspace .paper-dialog-tabs { display:flex; flex-wrap:wrap; gap:8px; border-bottom:1px solid #dce6e1; padding-bottom:14px; margin-bottom:14px; }
.personal-workspace .paper-dialog-tabs button { background:#eef4f1; color:#315d4f; border-color:#d5e4dd; }
.personal-workspace .paper-dialog-tabs button[aria-selected="true"] { background:#087f69; color:#fff; }
.personal-workspace .paper-dialog-tabs a { margin-left:auto; align-self:center; color:#087f69; }
.personal-workspace .paper-compose-guide { background:#eff8f4; border:1px solid #cde5da; border-radius:9px; padding:15px 18px; margin-bottom:18px; }
.personal-workspace .paper-compose-guide h3 { margin-top:0; }
.personal-workspace .paper-compose-form { display:grid; gap:16px; }
.personal-workspace .paper-compose-form label { display:grid; gap:7px; font-weight:600; }
.personal-workspace .paper-compose-form textarea,.personal-workspace .paper-compose-form select { width:100%; padding:10px 12px; border:1px solid #c8d8d0; border-radius:7px; font:inherit; color:inherit; background:#fff; }
.personal-workspace .paper-compose-form textarea { min-height:85px; resize:vertical; }
.personal-workspace .paper-form-grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.personal-workspace .paper-upload { border:2px dashed #b6d8ca; background:#f7fbf9; padding:25px; border-radius:8px; text-align:center; cursor:pointer; }
.personal-workspace [data-paper-message]:not(:empty) { background:#edf7f2; border-left:3px solid #087f69; padding:12px; }
.personal-workspace .paper-request-list { padding:0; list-style:none; display:grid; gap:10px; max-height:220px; overflow:auto; }
.personal-workspace .paper-request-list li { padding:12px; border:1px solid #dde8e1; border-radius:8px; }
.personal-workspace .paper-request-list button { text-align:left; background:transparent; color:#12664f; border:0; padding:0; white-space:normal; }
.personal-workspace .paper-request-list small { display:block; margin-top:7px; color:#6b7973; }
.personal-workspace .paper-review-detail { padding:20px; border:1px solid #d7e5dd; border-radius:10px; margin-top:20px; overflow-wrap:anywhere; }
.personal-workspace .paper-origin,.personal-workspace .paper-selection { color:#08745b; font-weight:650; }
.personal-workspace .paper-result-summary { display:grid; grid-template-columns:125px minmax(0,1fr); gap:12px; }
.personal-workspace .paper-result-summary dt { font-weight:650; color:#496456; }
.personal-workspace .paper-result-summary dd { margin:0; white-space:pre-wrap; }
.personal-workspace .paper-review-detail pre { max-height:400px; overflow:auto; white-space:pre-wrap; background:#f2f5f3; padding:14px; }
.personal-workspace .paper-review-detail details { margin:18px 0; }
.personal-workspace .paper-review-actions { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
.personal-workspace .paper-review-actions form { display:grid; gap:10px; }
.personal-workspace .paper-fixture-label { color:#8b5a00; background:#fff5d9; padding:10px; }
@media(max-width:700px) { .personal-workspace .paper-form-grid { grid-template-columns:1fr; } .personal-workspace .paper-result-summary { grid-template-columns:1fr; } }
.personal-workspace .start-request-notice.local-execution-notice { position:static!important; right:auto; bottom:auto; z-index:auto; grid-column:1/-1; max-width:none; margin:0 0 12px; width:auto; }
.personal-workspace #experiment-dashboard-actions { flex-wrap:wrap; gap:8px; }
.personal-workspace .dashboard-actions .personal-primary-action { background:#087f69; border:1px solid #087f69; color:#fff; min-height:38px; padding:9px 13px; text-decoration:none; }
.personal-workspace .dashboard-actions .personal-primary-action:hover { background:#066552; }
.personal-workspace .personal-plan-shell { max-width:1040px; padding:28px 24px 64px; }
.personal-workspace .personal-settings-nav { display:flex; gap:18px; margin-bottom:18px; }
.personal-workspace .personal-settings-nav a { color:#087460; font-weight:600; }
.personal-workspace .personal-plan-shell > section,.personal-workspace .personal-registration-summary { padding:24px; margin:18px 0; background:#fff; border:1px solid #dce6e3; border-radius:12px; }
.personal-workspace .personal-plan-shell input,.personal-workspace .personal-plan-shell textarea,.personal-workspace .personal-plan-shell select { width:100%; box-sizing:border-box; padding:10px 12px; border:1px solid #cbd8d3; border-radius:7px; font:inherit; background:#fff; color:inherit; }
.personal-workspace .personal-plan-shell textarea { min-height:92px; }
.personal-workspace .personal-plan-shell summary { cursor:pointer; font-weight:600; color:#086f5c; padding:9px 0; }
.personal-workspace [data-settings-editor] { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }
.personal-workspace [data-settings-editor] .field:first-of-type,.personal-workspace [data-settings-editor] .field:nth-of-type(2),.personal-workspace [data-settings-editor] > label,.personal-workspace [data-settings-editor] > textarea,.personal-workspace [data-settings-editor] > details,.personal-workspace .personal-editor-save { grid-column:1/-1; }
.personal-workspace .personal-plan-status,.personal-workspace .personal-apply-note { background:#eef8f4!important; color:#155c4d; }
.personal-workspace .personal-plan-spinner { display:none; width:22px; height:22px; border:2px solid #b3ddd1; border-top-color:#087f69; border-radius:50%; animation:personal-run-orbit 1s linear infinite; }
.personal-workspace [data-plan-status][data-status="running"] .personal-plan-spinner,.personal-workspace [data-plan-status][data-status="pending"] .personal-plan-spinner { display:block; }
.personal-workspace [data-plan-status][data-status="failed"] { border-color:#cd8d87; background:#fff6f5!important; }
.personal-workspace .personal-apply-note { padding:12px 14px; border-radius:7px; }
.personal-workspace .personal-dataset-card { border:1px solid #dce6e3; border-radius:10px; padding:18px; margin:14px 0; }
.personal-workspace .personal-dataset-card small { display:block; color:#64766d; margin-top:10px; }
.personal-workspace .personal-dataset-card form { margin:10px 0; }
.personal-workspace .personal-plan-shell button { min-height:39px; }
.personal-workspace [data-plan-inline] { border-left:3px solid #8ccab6; padding:8px 12px; background:#f0f8f5; color:#276250; }
.personal-workspace [data-plan-dashboard] { display:inline-flex; margin:10px 0; color:#087f69; font-weight:600; }
.personal-workspace [data-plan-dashboard][aria-disabled="true"] { pointer-events:none; color:#71817b; }
.personal-workspace [hidden] { display:none!important; }
@media(max-width:700px) { .personal-workspace [data-settings-editor] { grid-template-columns:1fr; } .personal-workspace .personal-plan-shell { padding:18px 12px 48px; } .personal-workspace .personal-plan-shell > section { padding:16px; } }
'''


def _experiment_name(option):
    slug = option.get("value", "")
    label = option.get_text(" ", strip=True)
    parts = label.split(" | ", 2)
    name = parts[1].strip() if len(parts) > 1 and parts[0] == slug else label
    return name if name and name not in {'-', slug} else '이름 없는 실험'


def decorate_personal_trial_list(soup, *, personal=False, competition=None):
    containers = [node.parent for node in soup.select('.artifact-chip')]
    seen = set()
    for container in containers:
        if id(container) in seen:
            continue
        seen.add(id(container))
        chips = list(container.select('.artifact-chip'))
        ordered = []
        for label in ('계획', '구조', '점수'):
            node = next((node for node in chips if node.get_text(strip=True) == label), None)
            if node is None:
                node = soup.new_tag('span', attrs={'class':'artifact-chip disabled'})
                node.string = label
            ordered.append(node)
        for node in chips:
            node.extract()
        for node in ordered:
            container.append(node)
        for node in chips:
            if node.get_text(strip=True) not in ('계획','구조','점수'):
                container.append(node)
    if personal:
        for row in soup.select('.trial-table tr'):
            cells = row.find_all(['th','td'], recursive=False)
            for index in (5,9):
                if len(cells) > index:
                    cells[index]['hidden'] = ''
        for group in soup.select('.trial-table colgroup'):
            for index, node in enumerate(group.find_all('col', recursive=False)):
                if index in (5,9):
                    node['style'] = 'visibility:collapse'
        for term in soup.select('.mobile-trial-card dt'):
            if term.get_text(strip=True) in {'submit','제출'}:
                term.parent['hidden'] = ''
    for node in soup.select("[data-open-trial-detail]"):
        label = "회차 상세 보기"
        node.clear()
        text = soup.new_tag("span", attrs={"class": "desktop-command-label"})
        text.string = label
        node.extend([soup.new_tag("i", attrs={"data-lucide": "chart-no-axes-combined", "aria-hidden": "true"}), text])
        node["title"] = node["aria-label"] = label
        node["class"] = [*node.get("class", []), "desktop-icon-only"]
    translations = {"trial":"회차", "local":"로컬 점수", "submit":"제출 점수", "axis":"개선축", "plan":"계획", "best":"베스트"}
    for node in soup.select(".trial-table th"):
        label = node.get_text(strip=True)
        if label in translations:
            node.string = translations[label]
    for node in soup.select(".trial-table td:nth-child(9) .badge"):
        if node.get_text(strip=True).casefold() == "best":
            node.string = "최고"
    if competition:
        from .trial_change_summary import decorate_trial_changes
        decorate_trial_changes(soup, competition)


def decorate_personal_page(soup):
    if not soup.body or not soup.head:
        return
    from .personal_experiment import load_registration

    current_experiment = soup.select_one('#current-competition')
    if current_experiment and load_registration(current_experiment.get('value', '')):
        for submit in soup.select('[data-submit-trial]'):
            submit.decompose()
        toolbar = soup.select_one('.dashboard-actions')
        if toolbar:
            link = soup.new_tag('a', href='/?' + urlencode({'competition': current_experiment['value'], 'details': '1'}))
            link['class'] = ['personal-primary-action']
            link['id'] = 'personal-settings-button'
            link.string = '실험 설정 · 데이터 관리'
            toolbar.append(link)
            data = soup.new_tag('a', href=link['href'] + '#personal-datasets', attrs={'class':'personal-primary-action', 'id':'personal-data-button'})
            data.string = '데이터 추가'
            toolbar.append(data)
        from .trial_class_comparison import render_class_comparison
        from .trial_compute_view import render_model_compute
        from bs4 import BeautifulSoup
        panel = soup.select_one('#trial-list-panel')
        if panel:
            # Always mount these two containers, even before any trial has
            # produced comparison/compute data -- the live dashboard update
            # (updateExecutionDashboard in web_app.py) injects content into
            # them by id once the first result exists, and it cannot create
            # an element that was never there in the first place. Without a
            # stable mount point, the panels stayed invisible until a full
            # page reload even after the first trial completed.
            comparison_container = soup.new_tag('div', attrs={'id': 'class-comparison-container'})
            comparison_html = render_class_comparison(current_experiment['value'])
            if comparison_html:
                comparison_container.append(BeautifulSoup(comparison_html, 'html.parser'))
            panel.insert_before(comparison_container)
            compute_container = soup.new_tag('div', attrs={'id': 'model-compute-container'})
            compute_html = render_model_compute(current_experiment['value'])
            if compute_html:
                compute_container.append(BeautifulSoup(compute_html, 'html.parser'))
            panel.insert_before(compute_container)
    preview_script = soup.new_tag("script")
    preview_script.string = '''(() => {
      document.querySelectorAll('form.personal-registration').forEach(form => {
        const status = form.querySelector('.personal-preview-status');
        const savedStatus = form.querySelector('.personal-autosave-status');
        const revision = form.elements.namedItem('input_revision');
        let saving = null;
        let changed = false;
        function updateDraftCard() {
          const grid = document.querySelector('.personal-catalog-grid');
          const filter = document.querySelector('.personal-catalog-filters [aria-current=page]');
          if (!grid || filter?.getAttribute('href').includes('kind=competitions')) return;
          const id = form.elements.namedItem('experiment_id').value;
          let card = [...grid.querySelectorAll('a')].find(item => {
            const query = new URL(item.href).searchParams;
            return (query.get('competition') || query.get('resume')) === id;
          });
          if (!card) {
            grid.querySelector('p')?.remove();
            card = document.createElement('a');
            card.className = 'personal-catalog-card';
            card.href = '/experiments?' + new URLSearchParams({resume:id});
            grid.appendChild(card);
          }
          const title = document.createElement('strong');
          title.textContent = form.elements.namedItem('title').value || '작성 중인 개인 실험';
          const detail = document.createElement('small');
          detail.textContent = `개인 실험 · ${form.elements.namedItem('metric').value || '평가 지표 미설정'} · 작성 중`;
          card.replaceChildren(title, detail);
        }
        function currentBody() {
          return new URLSearchParams(new FormData(form));
        }
        async function saveDraft() {
          changed = true;
          if (saving) return saving;
          saving = (async () => {
            while (changed) {
              changed = false;
              revision.value = String(Number(revision.value) + 1);
              savedStatus.textContent = '초안 저장 중…';
              const response = await fetch('/_desktop/personal-draft', {method:'POST', body:currentBody(), keepalive:true});
              const result = await response.json();
              if (!response.ok || !result.ok) throw Error(result.message || '초안을 저장하지 못했습니다.');
              savedStatus.textContent = '초안 저장됨 · 실험 목록에서 이어서 작성할 수 있습니다.';
              updateDraftCard();
            }
          })();
          try { await saving; }
          finally { saving = null; }
        }
        form.personalSaveDraft = saveDraft;
        function saveInput() {
          saveDraft().catch(error => { savedStatus.textContent = `저장 실패 · ${error.message}`; });
        }
        form.addEventListener('input', saveInput);
        form.addEventListener('change', saveInput);
        form.addEventListener('input', () => form.closest('#new-experiment-modal')?.querySelector('[data-registration-review]')?.remove());
        window.addEventListener('pagehide', () => {
          if (!changed && !saving) return;
          revision.value = String(Number(revision.value) + 1);
          navigator.sendBeacon('/_desktop/personal-draft', currentBody());
        });
        form.addEventListener('invalid', event => {
          const label = document.querySelector(`label[for="${event.target.id}"]`);
          status.textContent = `${label?.textContent || '필수 항목'}을 입력해 주세요.`;
        }, true);
        form.addEventListener('submit', async event => {
          event.preventDefault();
          const button = event.submitter || form.querySelector('button[value="preview"]');
          status.innerHTML = '<span class="personal-run-core" aria-hidden="true"><span></span><span></span><span></span></span><span>초안을 저장하고 첫 계획서를 준비하고 있습니다…</span>';
          button.disabled = true;
          form.inert = true;
          form.setAttribute('aria-busy', 'true');
          try {
            if (form.personalUploadPromise) await form.personalUploadPromise;
            if (form.personalUploadFailed) throw Error('첨부를 다시 시도한 뒤 계획서를 확인하세요.');
            await saveDraft();
            const body = currentBody();
            body.set('action', 'preview');
            const response = await fetch(form.getAttribute('action'), {method:'POST', body});
            const html = await response.text();
            if (!html.includes('personal-plan-shell')) throw Error(`계획서 요청에 실패했습니다 (${response.status}).`);
            if (form.closest('#new-experiment-modal')) {
              window.showRegistrationReview(form, html);
              const updated = new DOMParser().parseFromString(html,'text/html').querySelector('form.personal-registration [name="input_revision"]');
              if(updated) revision.value = updated.value;
              status.textContent = '';
              button.disabled = false;
              form.inert = false;
              form.removeAttribute('aria-busy');
            } else {
              document.open(); document.write(html); document.close();
              window.scrollTo(0, 0);
            }
          } catch (error) {
            status.textContent = `${error.message} 입력 내용은 유지됩니다. 다시 시도해 주세요.`;
            button.disabled = false;
            form.inert = false;
            form.removeAttribute('aria-busy');
          }
        });
      });
    })();'''
    soup.body.append(preview_script)
    upload_script = soup.new_tag("script")
    upload_script.string = '''(() => {
      document.querySelectorAll('[data-personal-upload]').forEach(widget => {
        const form = widget.closest('form');
        const zone = widget.querySelector('[data-personal-drop-zone]');
        const input = widget.querySelector('[data-personal-file-input]');
        const status = widget.querySelector('[data-personal-upload-status]');
        const retry = widget.querySelector('[data-personal-upload-retry]');
        const fileList = widget.querySelector('[data-personal-upload-files]');
        let queue = [];
        let uploading = false;
        form.addEventListener('personal-registration-reset', () => {
          queue = []; retry.hidden = true; status.textContent = '';
          form.personalUploadFailed = false; form.personalUploadPromise = null;
          renderFiles();
        });
        function renderFiles() {
          fileList.replaceChildren();
          queue.forEach((file,index) => {
            const item=document.createElement('li');
            const name=document.createElement('span');
            name.textContent=file.name;
            const remove=document.createElement('button');
            remove.type='button'; remove.textContent='×'; remove.disabled=uploading;
            remove.setAttribute('aria-label',`${file.name} 첨부 취소`);
            remove.addEventListener('click',() => {
              queue.splice(index,1);
              if(!queue.length) {
                retry.hidden=true; status.textContent='';
                form.personalUploadPromise=null; form.personalUploadFailed=false;
              }
              renderFiles();
            });
            item.append(name,remove); fileList.appendChild(item);
          });
        }
        async function uploadFiles() {
          if (uploading || !queue.length) return form.personalUploadPromise;
          uploading = true;
          form.personalUploading = true;
          const submitButtons = [...form.querySelectorAll('button:not([type]),button[type="submit"]')].map(button => [button, button.disabled]);
          submitButtons.forEach(([button]) => { button.disabled = true; });
          renderFiles();
          retry.hidden = true;
          form.personalUploadFailed = false;
          const job = (async () => {
            if (form.personalSaveDraft) await form.personalSaveDraft();
            while (queue.length) {
              const files = queue.slice();
              status.replaceChildren();
              const core = document.createElement('span');
              core.className = 'personal-run-core';
              core.setAttribute('aria-hidden','true');
              for(let i=0;i<3;i++) core.appendChild(document.createElement('span'));
              status.append(core, document.createTextNode(`${files.map(file=>file.name).join(', ')} · 저장 및 압축 해제 중…`));
              const body = new FormData();
              files.forEach(file => body.append('file', file, file.name));
              const query = new URLSearchParams({experiment_id:form.elements.namedItem('experiment_id').value, context:widget.dataset.uploadContext});
              const response = await fetch('/_desktop/personal-upload?' + query, {method:'POST',body});
              const result = await response.json();
              if (!response.ok || !result.ok) throw Error(result.message || '데이터를 첨부하지 못했습니다.');
              const path = form.elements.namedItem(widget.dataset.pathField);
              if (widget.dataset.uploadContext === 'dataset' || !path.value) path.value = result.path;
              if (form.personalSaveDraft) await form.personalSaveDraft();
              queue.splice(0,files.length);
              status.textContent = `${files.map(file=>file.name).join(', ')} · ${result.saved.length}개 파일 저장됨` + (result.skipped.length ? ` · ${result.skipped.length}개 항목 제외됨` : '');
            }
          })();
          form.personalUploadPromise = job;
          try { await job; }
          catch(error) {
            form.personalUploadFailed = true;
            status.textContent = `첨부 실패 · ${error.message}`;
            retry.hidden = false;
          } finally {
            uploading = false; form.personalUploading = false;
            submitButtons.forEach(([button, disabled]) => { button.disabled = disabled; });
            renderFiles();
          }
        }
        function addFiles(files) { queue.push(...Array.from(files)); renderFiles(); uploadFiles(); }
        zone.addEventListener('click', event => { if(event.target !== input) input.click(); });
        zone.addEventListener('keydown', event => {
          if(event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
        });
        input.addEventListener('change', () => { addFiles(input.files); input.value=''; });
        ['dragenter','dragover'].forEach(name => zone.addEventListener(name,event => {event.preventDefault();zone.classList.add('dragover');}));
        ['dragleave','drop'].forEach(name => zone.addEventListener(name,event => {event.preventDefault();zone.classList.remove('dragover');}));
        zone.addEventListener('drop',event => addFiles(event.dataTransfer.files));
        retry.addEventListener('click',uploadFiles);
      });
    })();'''
    soup.body.append(upload_script)
    registration = soup.select_one(".personal-catalog-registration, #new-experiment-modal .modal")
    if registration and (existing_form := registration.find("form")):
        from bs4 import BeautifulSoup

        platform_field = existing_form.select_one('[name="platform"]')
        selected_option = platform_field.select_one('option[selected]') if platform_field else None
        selected = selected_option.get("value", "") if selected_option else ""
        resume_data = soup.select_one('#personal-registration-resume')
        draft = json.loads(resume_data.string) if resume_data and resume_data.string else None
        if draft:
            selected = "local_research"
        selector = soup.new_tag("select", id="personal-registration-type")
        for value, text in [("", "실험 유형 선택"), ("local_research", "개인 실험"), ("kaggle", "Kaggle"), ("dacon", "데이콘")]:
            option = soup.new_tag("option", value=value)
            option.string = text
            if value == selected:
                option["selected"] = ""
            selector.append(option)
        label = soup.new_tag("label", attrs={"for": "personal-registration-type"})
        label.string = "실험 유형"
        existing_form.insert_before(label)
        existing_form.insert_before(selector)
        personal_form = BeautifulSoup(personal_registration_form(draft["values"], draft["experiment_id"]) if draft else personal_registration_form({}), "html.parser").find("form")
        if draft and draft.get("datasets"):
            personal_form.select_one('[data-personal-upload-status]').string = "첨부됨 · " + ", ".join(item["name"] for item in draft["datasets"])
        personal_form["data-registration-personal"] = ""
        personal_form["hidden"] = ""
        existing_form.insert_before(personal_form)
        existing_form["data-registration-competition"] = ""
        if not selected:
            existing_form["hidden"] = ""
        if platform_field:
            platform_field.find_parent("div", class_="field").decompose()
        platform_field = soup.new_tag("input", type="hidden", attrs={"name": "platform", "value": selected})
        existing_form.append(platform_field)
        script = soup.new_tag("script")
        script.string = '''(() => {
          const selector = document.getElementById('personal-registration-type');
          const personal = document.querySelector('[data-registration-personal]');
          const competition = document.querySelector('[data-registration-competition]');
          // The dashboard removes the registration dialog; its retained script
          // must not bind listeners to controls that no longer exist.
          if (!selector || !personal || !competition) return;
          function updateRegistration() {
            const type = selector.value;
            personal.hidden = type !== 'local_research';
            competition.hidden = !['kaggle', 'dacon'].includes(type);
            if (!competition.hidden) competition.querySelector('[name="platform"]').value = type;
          }
          selector.addEventListener('change', updateRegistration);
          updateRegistration();
        })();'''
        soup.body.append(script)
    experiment_names = {
        option.get("value", ""): _experiment_name(option)
        for option in soup.select("#dashboard-experiment option")
    }
    delete_modal = soup.select_one("#delete-modal")
    if delete_modal:
        delete_modal["data-direct-confirm"] = "true"
        confirmation = delete_modal.select_one("#delete-step-confirm")
        typed = delete_modal.select_one("#delete-step-type")
        field = delete_modal.select_one("#delete-confirm-input")
        if confirmation:
            confirmation["hidden"] = ""
        if typed:
            typed.attrs.pop("hidden", None)
            warning = soup.new_tag("p", attrs={"class": "hint"})
            warning.string = "회차, 산출물, 채팅 이력을 포함한 실험 기록이 영구 삭제됩니다."
            typed.insert(0, warning)
        if field:
            field["required"] = ""
            field["aria-label"] = "실험 삭제 확인 문구"
    soup.body["class"] = [*soup.body.get("class", []), "personal-workspace"]
    style = soup.new_tag("style", id="personal-workspace-style")
    style.string = DESKTOP_CSS
    soup.head.append(style)
    favicon = soup.new_tag("link", rel="icon", href="/_desktop/assets/app.ico")
    soup.head.append(favicon)

    run_notice = soup.select_one("#start-request-notice")
    execution = soup.select_one("#execution-active")
    if run_notice and execution:
        active = execution.get("value") == "1"
        status = execution.get("data-status") if active else None
        title, detail = {
            "starting": ("실험 시작 준비 중", "실행 작업을 준비하고 있습니다."),
            "running": ("실험 실행 중", "실행 상태가 자동으로 갱신됩니다."),
            "resuming": ("실험 재개 중", "이전 실행 지점에서 이어가는 중입니다."),
        }.get(status, ("실험 시작 요청 중", "실행 상태를 확인하고 있습니다."))
        if active:
            run_notice.attrs.pop("hidden", None)
            if trial := execution.get("data-trial"):
                detail = f"{trial} · {detail}"
        run_notice.clear()
        core = soup.new_tag("span", attrs={"class": "personal-run-core", "aria-hidden": "true"})
        core.extend(soup.new_tag("span") for _ in range(3))
        copy = soup.new_tag("span", attrs={"class": "personal-run-copy"})
        heading = soup.new_tag("strong")
        heading.string = title
        description = soup.new_tag("small")
        description.string = detail
        copy.extend([heading, description])
        run_notice.extend([core, copy])
        summary = soup.select_one('#experiment-summary')
        if summary:
            summary.insert(0, run_notice.extract())

    def icon(name):
        return soup.new_tag("i", attrs={"data-lucide": name, "aria-hidden": "true"})

    def command(node, name, *, title=None, compact=False):
        label = node.get_text(" ", strip=True)
        if title:
            label = title
        for child in list(node.contents):
            child.extract()
        text = soup.new_tag("span", attrs={"class": "desktop-command-label"})
        text.string = label
        node.extend([icon(name), text])
        node["title"] = label
        node["aria-label"] = label
        if compact:
            node["class"] = [*node.get("class", []), "desktop-icon-only"]

    sidebar = soup.select_one(".catalog-v2-sidebar")
    if sidebar:
        sidebar.clear()
        brand = soup.new_tag("a", href="/", attrs={"class": "personal-brand"})
        image = soup.new_tag("img", src="/_desktop/assets/app.png", alt="")
        title = soup.new_tag("div")
        strong = soup.new_tag("strong")
        strong.string = "Research Agent"
        subtitle = soup.new_tag("small")
        subtitle.string = "개인 연구실"
        title.extend([strong, subtitle])
        brand.extend([image, title])
        sidebar.append(brand)
        nav = soup.new_tag("nav", attrs={"class": "personal-nav"})
        for href, label, name in (("/experiments", "실험 목록", "layout-dashboard"),
                                  ("/_desktop/knowledge-graph", "전체 지식 그래프", "network"),
                                  ("/settings", "API 설정", "settings-2")):
            active = href == "/experiments" and soup.select_one("[data-personal-catalog]") is not None
            link = soup.new_tag("a", href=href, attrs={"class": "active" if active else ""})
            link.extend([icon(name), label])
            nav.append(link)
        sidebar.append(nav)
        options = soup.select("#dashboard-experiment option")
        caption = soup.new_tag("div", attrs={"class": "personal-section-label"})
        caption.string = "내 실험"
        count = soup.new_tag("span")
        count.string = str(len(options))
        caption.append(count)
        sidebar.append(caption)
        experiments = soup.new_tag("div", attrs={"class": "personal-experiments"})
        current = soup.select_one("#current-competition")
        for option in options:
            slug = option.get("value", "")
            link = soup.new_tag("a", href="/?" + urlencode({"competition": slug}), title=experiment_names[slug],
                                attrs={"class": "personal-experiment" + (" active" if current and current.get("value") == slug else "")})
            text = soup.new_tag("span")
            text.string = experiment_names[slug]
            link.extend([icon("flask-conical"), text])
            experiments.append(link)
        sidebar.append(experiments)
        footer = soup.new_tag("div", attrs={"class": "personal-sidebar-footer"})
        footer.append(soup.new_tag("span", attrs={"class": "personal-local-mark"}))
        title = soup.new_tag("div")
        title.string = "로컬 작업공간"
        small = soup.new_tag("small")
        small.string = "Windows · 개인 전용"
        title.append(small)
        footer.append(title)
        sidebar.append(footer)
    current = soup.select_one("#current-competition")
    heading = soup.select_one(".dashboard-v2-title > div")
    if current and current.get("value") and heading:
        link = soup.new_tag("a", href="/_desktop/knowledge-graph?" + urlencode({"competition": current["value"]}))
        link.extend([icon("network"), "이 실험의 지식 그래프"])
        heading.append(link)
    brand = soup.select_one(".catalog-v2-header .catalog-v2-brand strong")
    if brand:
        brand.string = "작업공간 / 대시보드"
    eyebrow = soup.select_one(".dashboard-v2-title .eyebrow")
    if eyebrow:
        eyebrow.string = "실험 작업공간"
    current = soup.select_one("#current-competition")
    heading = soup.select_one(".dashboard-v2-title h1")
    if current and current.get("value") and heading:
        heading.string = experiment_names.get(current["value"], current["value"])
        subtitle = soup.select_one('.dashboard-v2-title .subtitle')
        if subtitle:
            subtitle.string = '실험 진행과 회차별 결과를 확인하세요.'
        for node in soup.select('[data-open-modal="new-experiment-modal"], #new-experiment-modal'):
            node.decompose()
        for option in soup.select('#dashboard-experiment option'):
            option.string = _experiment_name(option)
        for node in soup.select('.dashboard-actions a[href^="/paper-review"]'):
            button = soup.new_tag('button', attrs={'type':'button','id':'paper-review-button',
                'data-open-modal':'paper-review-modal','class':'personal-primary-action'})
            button.string = '논문 검색'
            command(button, 'book-open-check', title='논문 검색')
            node.replace_with(button)
        if soup.select_one('#paper-review-button'):
            from .paper_modal import shell
            from bs4 import BeautifulSoup
            soup.body.append(BeautifulSoup(shell(current['value']),'html.parser'))
        for selector, name in (('#personal-data-button','database'),('#personal-settings-button','settings-2')):
            node = soup.select_one(selector)
            if node:
                command(node, name)
    controls = [
        ('#experiment-control-button', "play", "실험 제어", False),
        ('[data-open-modal="new-experiment-modal"]', "plus", "새 실험", False),
        ('#experiment-insight-button', "lightbulb", "인사이트", False),
        ('#experiment-feedback-button', "message-square", None, False),
        ('[data-open-modal="delete-modal"]', "trash-2", "실험 지우기", True),
        ('.dashboard-actions a[href="/settings"]', "key-round", "API 설정", True),
    ]
    for selector, name, title, compact in controls:
        for node in soup.select(selector):
            command(node, name, title=title, compact=compact)
    for node in soup.select(".tutorial-help-link"):
        node.decompose()
    decorate_personal_trial_list(soup, personal=bool(current and load_registration(current.get('value', ''))),
                                 competition=current.get('value') if current else None)
    for node in soup.select("button[data-close-modal]"):
        command(node, "x", title="닫기", compact=True)
    for node in soup.select(".dashboard-actions a"):
        if node.get_text(strip=True) == "새로고침":
            node['data-busy-refresh'] = ''
            command(node, "refresh-cw", compact=True)
    for node in soup.select('a'):
        if node.get_text(strip=True) == '새로고침' or node.get('aria-label') == '새로고침':
            node['data-busy-refresh'] = ''
    metrics = soup.select("#experiment-summary .metric")
    if metrics:
        value = metrics[0].select_one(".value")
        states = {"ready_next_trial":"다음 회차 준비", "running":"실행 중", "starting":"시작 중", "resuming":"재개 중", "paused":"중단됨", "completed":"완료", "failed":"실패", "await_human_review":"검토 대기"}
        if value and value.get_text(strip=True) in states:
            value.string = states[value.get_text(strip=True)]
    for node, name in zip(metrics, ("activity", "git-branch", "circle-check", "trophy", "message-square")):
        label = node.select_one(".label")
        if label:
            label.insert(0, icon(name))
    for selector, name in ((".progress-panel h2", "terminal"), ("#trial-list-panel h2", "list-filter")):
        node = soup.select_one(selector)
        if node:
            if selector == "#trial-list-panel h2":
                node.string = "실험 회차"
            node.insert(0, icon(name))
    library = soup.new_tag("script", src="/_desktop/assets/lucide.min.js")
    soup.body.append(library)
    soup.body.append(soup.new_tag("script", src="/_desktop/assets/registration.js"))
    soup.body.append(soup.new_tag('script', src='/_desktop/assets/busy.js'))
    soup.body.append(soup.new_tag('script', src='/_desktop/assets/settings.js'))
    soup.body.append(soup.new_tag('script', src='/_desktop/assets/progress.js'))
    soup.body.append(soup.new_tag('script', src='/_desktop/assets/paper-modal.js'))
    script = soup.new_tag("script")
    script.string = "if(window.lucide)lucide.createIcons();"
    soup.body.append(script)
