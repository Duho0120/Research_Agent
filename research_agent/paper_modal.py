"""Local literature dialog; existing service owns review and approval semantics."""
import json
from html import escape
from urllib.parse import urlencode
from bs4 import BeautifulSoup

from .cli_app import load_json
from .paper_review_bridge import review_root, _identifier, _STATUS_GUIDANCE, render_review_page
from .paper_request_editor import load_draft, completed_trials, target_trial, METHODS
from .paper_proposal import proposal_path, render_proposals, worker_command


def shell(competition):
    return f'''<div class="modal-backdrop" id="paper-review-modal" hidden data-paper-dialog data-competition="{escape(competition)}">
      <section class="modal modal-large paper-dialog" role="dialog" aria-modal="true" aria-labelledby="paper-dialog-title">
        <div class="modal-head"><div><h2 id="paper-dialog-title">논문 검색</h2><p>현재 실험 목표와 기록을 바탕으로 논문과 개선 아이디어를 탐색합니다.</p></div>
          <button type="button" class="icon-button" data-close-modal aria-label="닫기">×</button></div>
        <div class="paper-dialog-tabs"><button type="button" data-paper-tab="compose">새 검색</button><button type="button" data-paper-tab="history">검색 기록·결과</button>
          <a href="/_desktop/knowledge-graph?{urlencode({'competition':competition})}">지식 그래프 보기</a></div>
        <p data-paper-message role="status"></p><div data-paper-compose></div>
        <div data-paper-results hidden><div data-paper-history></div><div data-paper-detail></div></div>
      </section></div>'''


def public_draft(draft):
    return {'revision':draft['revision'], 'fields':draft['fields'],
            'uploads':[{'id':item['id'],'name':item['name']} for item in draft['uploads']]}


def _legacy_composer(competition):
    draft = load_draft(competition); fields = draft['fields']; trials = completed_trials(competition)
    def field(key,label,placeholder='',required=True):
        return f'<label>{label}<textarea name="{key}" maxlength="1200" {"required" if required else ""} placeholder="{escape(placeholder)}">{escape(fields.get(key,""))}</textarea></label>'
    choices = ''.join(f'<option value="{trial}" {"selected" if trial==fields.get("baseline") else ""}>{int(trial[6:])}회차</option>' for trial in trials)
    methods = ''.join(f'<option value="{key}" {"selected" if key==fields.get("method") else ""}>{text}</option>' for key,text in METHODS.items())
    uploads = ''.join(f'<li>{escape(item["name"])} <button type="button" data-paper-remove="{item["id"]}">첨부 제외</button></li>'
                      for item in draft['uploads'] if item['id'] in fields.get('attachments',[]))
    try:
        worker_command(competition,'LP-'+'0'*24,'prepare')
        service = '로컬 논문 서비스 연결을 확인했습니다. 요청 등록 후 기존 지식 확인을 시작할 수 있습니다.'
    except ValueError:
        service = '요청 초안은 저장할 수 있습니다. 처리를 시작하려면 로컬 Knowledge 서비스의 Python·앱 소스 경로 설정이 필요합니다.'
    return f'''<section class="paper-compose-guide"><h3>어떤 검토를 요청하면 좋을까요?</h3>
      <p>현재 실험의 문제와 확인할 기법을 구체적으로 적어 주세요. 예: “소수 클래스의 F1 개선에 클래스 가중치와 focal loss 중 어떤 근거가 있는가?”</p>
      <p>{escape(service)}</p><p>검토안을 채택해도 미시작 {int(target_trial(competition)[6:])}회차 계획에만 연결하며 학습을 자동 실행하지 않습니다.</p></section>
      <form class="paper-compose-form" data-paper-composer>
        <input type="hidden" name="competition" value="{escape(competition)}"><input type="hidden" name="draft_revision" value="{draft['revision']}">
        <input type="hidden" name="attachments" value="{escape(json.dumps(fields.get('attachments',[])))}">
        {field('question','검토할 질문','어떤 논문 근거를 확인하고 싶나요?')}
        {field('problem','현재 실험에서 해결하려는 문제','어느 클래스·조건에서 어떤 문제가 있나요?')}
        <div class="paper-form-grid"><label>비교 기준 회차<select name="baseline" required>{choices or '<option value="">완료된 회차 없음</option>'}</select></label>
          <label>검토할 변경 범위<select name="method">{methods}</select></label></div>
        {field('before','현재 사용 중인 방법','예: 클래스 가중치가 없는 교차엔트로피 손실')}
        {field('fixed','유지할 비교 조건','예: 데이터·검증 시나리오·전처리·모델 구조·학습 횟수 유지')}
        {field('success','개선 판단 기준','어떤 지표·클래스를 중점적으로 확인할까요?')}
        {field('source_hint','논문 제목·URL·DOI (선택)','검색 단서입니다. 특정 원문을 지정하려면 아래에 PDF를 첨부하세요.',False)}
        <div class="paper-upload" data-paper-drop tabindex="0" role="button" aria-label="논문 PDF 첨부">PDF를 놓거나 클릭해 첨부 · 최대 2편, 합계 64MB
          <input type="file" accept=".pdf,application/pdf" multiple hidden data-paper-file></div>
        <ul data-paper-uploads>{uploads}</ul><p>PDF는 원문 분석 대상으로 연결합니다. 제목·URL은 검색 단서이며 원문 확보 여부는 처리 결과에서 확인합니다.</p>
        <p data-paper-draft-status role="status">{'저장된 초안을 불러왔습니다.' if draft['revision'] else '입력 내용은 초안으로 자동 저장됩니다.'}</p>
        {'' if trials else '<p>요청 등록에는 로컬 평가가 완료된 기준 회차가 필요합니다. 지금은 초안을 저장할 수 있습니다.</p>'}
        <button type="submit" {'disabled' if not trials else ''}>검토 요청 등록</button>
      </form>'''


def composer(competition):
    from .paper_search_entry import offer
    draft=load_draft(competition)
    entry=offer(competition)
    suggested=escape(entry.get('direction',''))
    guide=(f'<h3>이번에 조사할 방향</h3><p>{suggested}</p>'
           f'<p>비교 기준 {int(entry["baseline"][6:])}회차 · 최신 목표와 이전 실험·실패 기록을 참고합니다.</p>'
           if entry['ready'] else '<p>'+escape(entry['message'])+'</p>')
    if entry.get('notice'):
        guide+='<p>'+escape(entry['notice'])+'</p>'
    resume=''
    if entry.get('proposal'):
        key=escape(entry['proposal']);label=escape(entry['label'])
        if entry['action']=='view':
            resume=f'<button type="button" data-paper-proposal="{key}">{label}</button>'
        else:
            resume=f'<button type="button" data-paper-resume="{key}" data-paper-resume-action="{entry["action"]}">{label}</button><p>이어서 검색은 저장된 요청을 그대로 사용합니다. 추가 입력은 새 검색에 적용됩니다.</p>'
    try:
        worker_command(competition,'LP-'+'0'*24,'prepare')
        service=''
    except ValueError:
        service='<p>논문 처리 환경 연결이 필요합니다. 검색 방향과 요청은 저장할 수 있습니다.</p>'
    current_method=draft['fields'].get('method') or 'research_strategy'
    methods=''.join(f'<option value="{key}" {"selected" if key==current_method else ""}>{text}</option>' for key,text in METHODS.items())
    return f'''<section class="paper-compose-guide">{guide}{resume}{service}</section>
      <form class="paper-compose-form" data-paper-composer>
        <input type="hidden" name="competition" value="{escape(competition)}">
        <input type="hidden" name="draft_revision" value="{draft['revision']}">
        <input type="hidden" name="mode" value="autonomous"><input type="hidden" name="followup_parent" value="{escape(draft['fields'].get('followup_parent',''))}">
        <label>추가로 원하는 방향이 있나요? (선택)<textarea name="question" maxlength="1200" placeholder="비워 두면 위 방향으로 검색합니다. 더 살펴보고 싶은 점이 있을 때만 적어 주세요.">{escape(draft['fields'].get('question',''))}</textarea></label>
        <label>검토할 변경 범위 (선택)<select name="method">{methods}</select></label>
        <p data-paper-draft-status role="status">추가 입력 없이 시작할 수 있습니다. 작성한 내용은 초안으로 자동 저장됩니다.</p>
        <p>외부 처리·비용은 승인 후 진행하며, 계획에 반영해도 학습은 자동으로 시작하지 않습니다.</p>
        <button type="submit" {'' if entry['ready'] else 'disabled'}>이 방향으로 검색</button>
      </form>'''


def history(competition):
    from .paper_search_entry import topic_id
    from .paper_run_status import health,label
    from datetime import datetime,timedelta,timezone
    directory=proposal_path(competition,'LP-'+'0'*24).parent
    groups={};linked=set()
    for path in sorted(directory.glob('LP-*.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        row=load_json(path)
        if not row.get('declared'):continue
        linked.add(row.get('request_id'))
        title=(row.get('research_direction') or row['declared']['question']).split('\n')[0].removeprefix('연구 방향: ')
        group=groups.setdefault(topic_id(title),{'title':title,'rows':[]})
        stamp=row.get('created_at','')
        try:stamp=datetime.fromisoformat(stamp).astimezone(timezone(timedelta(hours=9))).strftime('%m/%d %H:%M')
        except ValueError:pass
        relation={'new':'최초 요청','revision':'입력 재구성','followup':'후속 조사'}.get(row.get('relation'),'이전 요청')
        group['rows'].append(f'<li><button type="button" data-paper-proposal="{path.stem}">{escape(relation)} · {escape(stamp)}</button><small>{escape(label(health(row)))}</small></li>')
    html='<h3>저장된 검색</h3>'
    for index,group in enumerate(groups.values()):
        html+=f'<details class="paper-request-group" data-paper-topic="{topic_id(group["title"])}" {"open" if index==0 else ""}><summary>{escape(group["title"])} · 기록 {len(group["rows"])}개</summary><ul class="paper-request-list">'+''.join(group['rows'])+'</ul></details>'
    if not groups:html+='<p>등록된 요청이 없습니다.</p>'
    root=review_root()
    if root:
        for path in sorted((root/competition/'reports').glob('PR-*.md'),reverse=True):
            if path.stem not in linked:html+=f'<button type="button" data-paper-report="{escape(path.stem)}">이전 검토 보고서</button>'
    return html


def detail(competition, key='', report=''):
    if report:
        _identifier(report,r'PR-[a-f0-9]{16}')
        page = BeautifulSoup(render_review_page(competition,review_root(),request_id=report),'html.parser')
        return ''.join(str(node) for node in page.select('.knowledge-card'))
    if not key:
        return '<p>요청이나 제안을 선택하면 상태와 결과를 확인할 수 있습니다.</p>'
    row = load_json(proposal_path(competition,key))
    if row.get('competition') != competition:
        raise ValueError('다른 실험의 요청입니다.')
    status = row['status']; spec = row['declared']
    from .paper_run_status import health,label as state_label
    current=health(row)
    label, guidance = _STATUS_GUIDANCE.get(status,({'proposed':'접수·처리 대기','skipped':'건너뜀'}.get(status,status),''))
    label=state_label(current)
    origin = '연구자 직접 요청' if row.get('origin')=='researcher' else '에이전트가 제안한 조사'
    body = f'<article class="paper-review-detail"><p class="paper-origin">{origin}</p><h3>{escape(label)}</h3><p>{escape(guidance)}</p><h4>{escape(spec["question"].splitlines()[0])}</h4><p>{escape(spec["problem"])}</p>'
    if row.get('auto_granted'):
        body += '<p>이미 승인하신 비용·모델 범위에 따라 외부 조사를 자동으로 진행했습니다.</p>'
    from .paper_pre_authorization import active as active_pre_authorization
    from .paper_proposal import paper_policy
    pre_auth = active_pre_authorization(competition, paper_policy())
    if pre_auth:
        body += f'<p>비용·모델 범위 사전승인 적용 중 (연구자, {escape(pre_auth["granted_at"])}) · 아래 작업에서 취소할 수 있습니다.</p>'
    from .paper_run_status import STAGES
    card = row.get('draft') or row.get('review_card')
    if card:
        def show(value):
            return escape(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2))
        change = card.get('declared_change',{}); plan = card.get('plan',{})
        body += '<h4>선정 아이디어와 이유</h4><dl class="paper-result-summary">'
        for title,value in [('선정 아이디어',plan.get('proposed_change') or card.get('idea',{}).get('title')),
                            ('선정 이유',row.get('selection_reason') or card.get('trial_value',{}).get('reason') or plan.get('rationale') or plan.get('reason') or card.get('idea',{}).get('rationale')),
                            ('제외한 후보',[item for item in (row.get('search_outcomes') or []) if isinstance(item,dict) and item.get('outcome') in {'excluded','rejected','insufficient_evidence','unavailable','no_transfer'}] or card.get('excluded_candidates') or plan.get('excluded_candidates'))]:
            body+=f'<dt>{title}</dt><dd>{show(value) if value else "서비스 결과에 별도 기록이 없습니다."}</dd>'
        for title,value in [('논문',card.get('paper',{}).get('filename')),('핵심 내용',card.get('idea',{}).get('title')),
                            ('변경 전',change.get('before')),('변경 후',change.get('after')),
                            ('적용 방법',plan.get('proposed_change')),('유지할 비교 조건',plan.get('fixed_conditions')),('성공 기준',plan.get('success_rule')),
                            ('기각·한계',plan.get('reject_rule')),('추가 전제',plan.get('missing_prerequisites')),
                            ('데이터·연산 요구',plan.get('compute_requirements') or plan.get('resource_requirements') or plan.get('required_data') or card.get('trial_value',{}).get('cost_and_feasibility'))]:
            if value not in (None,'',[]): body += f'<dt>{title}</dt><dd>{show(value)}</dd>'
        body += '</dl>'
        if not card.get('trial_value',{}).get('cost_and_feasibility') and not any(plan.get(field) for field in ('compute_requirements','resource_requirements','required_data')):
            body += '<p>추가 데이터·연산 요구는 서비스 결과에 별도로 기록되지 않았습니다. 적용 전에 확인하세요.</p>'
        if card.get('source_evidence'):
            body += '<h4>원문 근거</h4><ul>'
            for item in card['source_evidence']:
                if isinstance(item,dict):
                    page = str(item['page'])+'쪽' if item.get('page') else '쪽수 미확인'
                    excerpt = item.get('quote') or item.get('excerpt') or item.get('text') or '근거 위치가 기록됐습니다.'
                    body += f'<li>{escape(page)} · {show(excerpt)}</li>'
                else:
                    body += f'<li>{show(item)}</li>'
            body += '</ul>'
    if row.get('test_fixture'):
        body += '<p class="paper-fixture-label">화면 검증용 결과 예시 · 실제 논문 검토 결과가 아닙니다.</p>'
    body += f'<p>비교 기준 {int(row["baseline"][6:])}회차 · 적용 후보 {int(row["planning_trial"][6:])}회차</p>'
    if row.get('attachment_names'):
        body += '<p>첨부 원문: '+escape(', '.join(row['attachment_names']))+'</p>'
    hint = row.get('request_fields',{}).get('source_hint')
    if hint:
        body += '<p>논문 검색 단서: '+escape(hint)+'</p>'
    if status=='proposed':
        body += '<p>기존 지식 확인 → 필요한 외부 처리 범위 확인 → 결과 검토 → 다음 계획 연결 순서로 진행합니다.</p>'
    body+='<section class="paper-current-state"><strong>'+escape(state_label(current))+'</strong>'
    if current.get('stage'):body+='<p>현재 단계: '+escape(STAGES.get(current['stage'],current['stage']))+'</p>'
    if current.get('reason') and not current['active']:body+='<p>'+escape(current['reason'])+'</p>'
    detail_lines=''
    if current.get('input_bytes') is not None:detail_lines+=f'<p>입력 {current["input_bytes"]:,} / {current["input_limit"]:,}바이트</p>'
    elif current.get('code')=='input_limit':detail_lines+='<p>이전 요청의 입력 크기는 기록되지 않았습니다. 현재 입력 상한은 '+str(current['input_limit'])+'바이트입니다.</p>'
    if current.get('api_calls') is not None:detail_lines+=f'<p>같은 연구 질문의 API 호출 {current["api_calls"]}건 · 비용 약정 {escape(str(current.get("committed_krw") or "0"))}원</p>'
    if detail_lines:body+='<details><summary>처리 세부 정보 (입력 크기·호출 수·비용)</summary>'+detail_lines+'</details>'
    if current.get('code')=='input_limit' and row.get('context_version',1)<2:
        body+=f'<button type="button" data-paper-rebuild="{escape(row.get("research_direction") or spec["question"])}" data-paper-parent="{key}">입력 재구성 준비</button><p>기존 기록은 보존합니다. 새 입력 범위는 외부 처리 전에 다시 확인합니다.</p>'
    rejected=(row.get('retrieval') or {}).get('shared',{}).get('rejected',[])
    if rejected:
        body+='<details><summary>기존 근거 선별 내역</summary><ul>'+''.join('<li>'+escape(str(item.get('paper') or '공유 논문'))+' · '+escape(item['reason'])+'</li>' for item in rejected)+'</ul></details>'
    body+='</section>'
    if row.get('selection'):
        body += '<p class="paper-selection">'+('다음 회차 연결 완료 · 실행 전에 기준·중복·설정 변경을 다시 확인합니다.' if row['selection']=='adopt' else '기존 계획을 유지하기로 했습니다.')+'</p>'
    legacy = BeautifulSoup(render_proposals(competition,key),'html.parser')
    if row.get('mode')=='autonomous':
        for form in list(legacy.select('form')):
            action=form.select_one('[name="action"]')
            value=action.get('value') if action else None
            if value in {'hold','reject','keep_plan'}:form.decompose()
            elif value in {'approve','draft','adopt'}:
                button=form.select_one('button')
                if button:button.string='다음 실험 계획에 반영'
    for form in list(legacy.select('form')):
        action=form.select_one('[name="action"]')
        value=action.get('value') if action else None
        if (value in {'resume','continue'} and not current['resumable']) or row.get('research_hold'):
            form.decompose()
    forms = ''.join(str(form.extract()) for form in list(legacy.select('form')))
    body += '<details><summary>전체 검토안·처리 범위·비용 안내</summary>'+str(legacy)+'</details>'
    if row.get('request_id'):
        report_html = detail(competition,report=row['request_id'])
        body += '<details><summary>근거·진행 단계·토큰·비용 보고서</summary>'+report_html+'</details>'
    if status=='awaiting_external_approval':
        from .paper_runtime_policy import snapshot
        policy=snapshot()
        body += f'<p>비용 한도는 요청당 {policy["per_request_krw"]}원, 하루 {policy["daily_krw"]}원입니다. 위의 전달 범위와 원장을 확인한 뒤 승인하세요.</p>'
    if row.get('mode')=='autonomous' and status=='awaiting_review':
        body+='<p>계획에 반영하면 검토된 근거·위키 변경을 승인하고 미시작 다음 회차에 연결합니다. 학습은 시작하지 않습니다.</p>'
    body += '<div class="paper-review-actions">'+forms+'</div></article>'
    if row.get('mode')=='autonomous':
        body=body.replace('다음 회차에 반영','다음 실험 계획에 반영')
        extra=f'<div class="paper-review-actions"><button type="button" data-paper-parent="{key}" data-paper-followup="{escape(row.get("research_direction") or "")}">추가 조사 요청</button>'
        extra+=f'<form action="/_desktop/paper-action" method="post"><input type="hidden" name="competition" value="{escape(competition)}"><input type="hidden" name="proposal" value="{key}"><button name="action" value="{'research_unhold' if row.get('research_hold') else 'research_hold'}">{'보류 해제' if row.get('research_hold') else '보류'}</button></form></div>'
        body+=('<p>보류된 검색입니다. 결과와 기존 계획은 보존됩니다.</p>' if row.get('research_hold') and not row.get('selection') else '')+extra
    return body


def panel(competition, key='', report='', include_composer=True):
    load_draft(competition)  # Verify registration before reading any review directory.
    return {'composer':composer(competition) if include_composer else '', 'history':history(competition),
            'detail':detail(competition,key,report), 'draft':public_draft(load_draft(competition))}
