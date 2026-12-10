"""Researcher-authored requests using the existing local literature service."""
import hashlib
import json
import threading
from pathlib import Path
from uuid import uuid4

from .cli_app import load_json, save_json_atomic, loop_state_path
from .paths import competition_dir, experiment_dir, trial_dir
from .store import now_iso
from .paper_review_bridge import _identifier, _fingerprint, experiment_facts, review_root
from . import paper_proposal as proposals

lock = threading.RLock()
METHODS = {'loss_objective':'손실함수·클래스 불균형', 'model_architecture':'모델 구조',
           'feature_engineering':'입력 특성', 'data_loading':'데이터 구성', 'training_procedure':'학습 방법'}
METHODS['research_strategy']='모델·특성·학습 방법 탐색'
FIELDS = ('question','problem','source_hint','method','before','fixed','success','baseline','followup_parent')


def _registered(competition):
    competition = _identifier(competition)
    if not (competition_dir(competition) / 'state.yaml').is_file():
        raise ValueError('등록된 실험을 선택하세요.')
    return competition


def draft_path(competition):
    return competition_dir(_registered(competition)) / 'paper_request_draft.json'


def completed_trials(competition):
    return [folder.name for folder in sorted(experiment_dir(_registered(competition)).glob('trial_*'), reverse=True)
            if (folder / 'metrics.json').is_file() and folder.name[6:].isdigit()]


def target_trial(competition):
    from .personal_experiment import load_registration, next_settings_trial
    personal_next = next_settings_trial(competition)[0] if load_registration(competition) else None
    from .trial_artifacts import trial_artifact_exists
    started = [int(folder.name[6:]) for folder in experiment_dir(competition).glob('trial_*')
               if folder.name[6:].isdigit() and any(trial_artifact_exists(folder, name) for name in
                  ('metrics.json','workspace_run.json','workspace_coding_result.json','personal_runtime_context.json'))]
    if personal_next:
        started.append(int(personal_next[6:])-1)
    loop = load_json(loop_state_path())
    if loop.get('competition') == competition and loop.get('status') in {'running','starting','resuming'}:
        current = str(loop.get('current_trial') or '')
        if current.startswith('trial_') and current[6:].isdigit():
            started.append(int(current[6:]))
    return f'trial_{max(started, default=0)+1:03}'


def load_draft(competition):
    saved = load_json(draft_path(competition))
    if saved:
        return saved
    trials = completed_trials(competition)
    return {'revision':0, 'uploads':[], 'fields':dict.fromkeys(FIELDS, '') | {
        'method':'research_strategy', 'baseline':trials[0] if trials else '', 'attachments':[]}}


def save_draft(competition, form):
    with lock:
        draft = load_draft(competition)
        values = {key:(form.get(key) or [''])[0].strip() for key in FIELDS}
        if form.get('mode')==['autonomous']:
            values={**draft['fields'],'question':values['question'],'method':values['method'] or draft['fields'].get('method','research_strategy'),
                    'followup_parent':(form.get('followup_parent') or [draft['fields'].get('followup_parent','')])[0]}
        if values.get('followup_parent'):
            parent=load_json(proposals.proposal_path(competition,values['followup_parent']))
            if parent.get('competition')!=competition:raise ValueError('같은 실험의 검색 기록을 선택하세요.')
        if any(len(value)>1200 for value in values.values()):
            raise ValueError('각 입력은 1,200자 이내로 작성하세요.')
        attachments = json.loads((form.get('attachments') or ['[]'])[0])
        known = {item['id'] for item in draft['uploads']}
        if not isinstance(attachments,list) or len(attachments)>2 or any(not isinstance(key,str) or key not in known for key in attachments):
            raise ValueError('첨부한 PDF 목록을 확인하세요.')
        values['attachments'] = list(dict.fromkeys(attachments))
        revision = int((form.get('draft_revision') or ['0'])[0])
        if revision != draft['revision']:
            if values == draft['fields']:
                return draft
            raise ValueError('다른 창의 초안이 저장됐습니다. 현재 입력을 복사해 둔 뒤 앱 화면을 새로고침해 확인하세요.')
        if values == draft['fields']:
            return draft
        draft.update(fields=values, revision=revision+1, updated_at=now_iso())
        save_json_atomic(draft_path(competition), draft)
        return draft


def upload_pdfs(competition, files):
    with lock:
        draft = load_draft(competition)
        selected = draft['fields'].get('attachments', [])
        if not files or len(selected)+len(files)>2:
            raise ValueError('요청 한 건에는 PDF를 최대 2편 첨부할 수 있습니다.')
        existing_bytes = sum(Path(item['path']).stat().st_size for item in draft['uploads']
                             if item['id'] in selected and Path(item['path']).is_file())
        if existing_bytes+sum(len(data) for _,data in files)>64*1024*1024:
            raise ValueError('PDF는 합계 64MB 이내로 첨부하세요.')
        if any(Path(name.replace('\\','/')).suffix.lower()!='.pdf' or not data.startswith(b'%PDF-') for name,data in files):
            raise ValueError('PDF 파일만 첨부하세요.')
        root = review_root()
        if root is None:
            raise ValueError('로컬 논문 서비스 경로를 확인하세요.')
        from .web_app import save_uploaded_files
        directory = root / _registered(competition) / 'request_uploads' / uuid4().hex
        if directory.resolve() != directory:
            raise ValueError('첨부 경로를 확인하세요.')
        for name,data in files:
            leaf = directory / uuid4().hex
            saved = save_uploaded_files([(name,data)], leaf)
            if saved.get('skipped') or len(saved.get('saved', []))!=1:
                raise ValueError('PDF 파일 이름과 첨부 내용을 확인하세요.')
            path = next(path for path in leaf.rglob('*') if path.is_file())
            entry = {'id':uuid4().hex, 'name':path.name, 'path':str(path),
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            draft['uploads'].append(entry)
            selected.append(entry['id'])
        draft['fields']['attachments'] = selected
        draft['revision'] += 1
        save_json_atomic(draft_path(competition), draft)
        return draft


def manual_revision(competition, planning):
    from .personal_experiment import settings_for_planner
    context = settings_for_planner(competition, planning)
    return context.get('input_revision') if context else None


def create_request(competition, form):
    with lock:
        draft = save_draft(competition, form)
        fields = draft['fields']
        brief=None
        if form.get('mode')==['autonomous']:
            from .paper_search_context import build
            selected_parent=fields.get('followup_parent','')
            selected_method=fields.get('method') or 'research_strategy'
            fields=build(competition,fields['question'],parent_id=selected_parent)
            fields['followup_parent']=selected_parent
            fields['method']=selected_method if selected_method in METHODS else fields['method']
            brief=fields.pop('brief')
        if any(not fields[key] for key in ('question','problem','before','fixed','success','baseline')) or fields['method'] not in METHODS:
            raise ValueError('질문·현재 문제·현재 방법·고정 조건·성공 기준과 비교 회차를 입력하세요.')
        if fields['baseline'] not in completed_trials(competition):
            raise ValueError('로컬 평가가 완료된 기준 회차가 필요합니다.')
        facts, decision = proposals._live(competition, fields['baseline'])
        planning = target_trial(competition)
        target = {'id':'requested_method','description':METHODS[fields['method']], 'value':fields['before']}
        fixed = {'id':'evaluation_protocol','description':'유지할 비교 조건',
                 'value':{'researcher_instruction':fields['fixed'], 'recorded_conditions':
                          {key:value for key,value in facts['trial_conditions'].items() if key not in {'value','cv_score','lb_score'}}}}
        attachments = [item for item in draft['uploads'] if item['id'] in fields['attachments']]
        for item in attachments:
            if not Path(item['path']).is_file() or hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError('첨부 PDF가 변경됐습니다. 다시 첨부하세요.')
        revision = _fingerprint([facts,decision])
        personal_revision = manual_revision(competition, planning)
        identity = [competition,revision,personal_revision,planning,fields,
                    [item['sha256'] for item in attachments]]
        search_key = None
        followup_of = None
        if brief:
            from .paper_search_entry import context_key, history_anchor
            search_key = context_key(brief)
            followup_of = history_anchor(competition)
            identity.extend([search_key, followup_of])
        from .paper_search_entry import topic_id, records
        topic=topic_id(draft['fields']['question'] or (brief or {}).get('suggested_direction') or fields['question'])
        related=[r for r in records(competition) if topic_id(r.get('research_direction') or r.get('declared',{}).get('question',''))==topic]
        parent=load_json(proposals.proposal_path(competition,fields['followup_parent'])) if fields.get('followup_parent') else (related[0] if related else None)
        if brief:
            from .paper_run_status import health
            # A stopped needs_input/needs_budget search is not always reusable: e.g. an oversized-input
            # stop explicitly calls for a fresh, narrower request, not a retry of the same one, and
            # paper_run_status.health() already knows which stopped reason actually permits continuing
            # (offer() below relies on the same check). Reusing it here regardless of that would
            # silently fold every later attempt back into a dead end the user can never get past.
            for prior in related:
                if (prior.get('search_context_key')==search_key and not prior.get('research_hold') and
                    prior.get('status') in {'proposed','running','paused','needs_input','needs_budget','awaiting_external_approval','awaiting_review'} and
                    (prior['status'] not in {'needs_input','needs_budget'} or health(prior)['resumable'])):
                    draft['last_proposal']=prior['id'];save_json_atomic(draft_path(competition),draft)
                    return prior['id'],draft
        relation=('followup' if fields.get('followup_parent') or parent and parent.get('status') in {'completed','completed_reused'} else 'revision') if parent else 'new'
        if brief:
            followup_of=parent['id'] if parent and relation=='followup' else None
            identity[-1]=followup_of
        key = 'LP-' + _fingerprint(identity)[:24]
        path = proposals.proposal_path(competition,key)
        if not path.exists():
            question = fields['question'] + ('\n논문 검색 단서: '+fields['source_hint'] if fields['source_hint'] else '')
            declared = {'project_name':competition, 'experiment_id':facts['baseline_trial']+':'+key,
                'question':question,'objective':'연구자가 지정한 범위에서 근거를 검토하고 다음 회차의 단일 변경을 제안한다.',
                'problem':fields['problem'],'success_criterion':fields['success'],
                'axis':{'current_axis':{'id':fields['method'],'label':METHODS[fields['method']],'rationale':fields['problem']},
                        'elements':[target,fixed],'allowed_targets':[target['id']],'fixed_elements':[fixed['id']]},
                'observations':[{'id':'O-baseline','statement':json.dumps(facts['trial_conditions'],ensure_ascii=False),
                                 'provenance':fields['baseline']+'/metrics.json'}],
                'constraints':['선택한 변경 요소 외의 비교 조건은 유지한다. 원문 근거 없이 적용을 확정하지 않는다.'],
                'execution_conditions':{'baseline_trial':fields['baseline']},
                'attachments':[{'path':item['path'],'sha256':item['sha256']} for item in attachments]}
            metrics = load_json(trial_dir(competition,fields['baseline'])/'metrics.json')
            if brief:
                declared['observations'].append({'id':'O-search-context','statement':json.dumps(brief,ensure_ascii=False,separators=(',',':')),
                                                 'provenance':'최신 연구 조건과 전체 비교 가능 기록에서 선별한 완전한 요약. 상세 이력은 로컬 보존.'})
                declared['objective']='폭넓은 논문 탐색과 근거 검토로 개선 아이디어를 선정하고 기존 지식 저장소에 축적한다.'
                declared['constraints'].append('선정·제외 후보의 이유, 적용 조건과 데이터·연산 요구를 명시한다. 알 수 없는 값은 미기록으로 표시한다.')
            if metrics.get('classification_report'):
                class_report=metrics['classification_report']
                if len(json.dumps(class_report,ensure_ascii=False).encode('utf-8'))>3500:
                    class_report={'macro_f1':class_report.get('macro_f1'),'labels_count':len(class_report.get('labels',[])),
                         'detailed_metrics_reference':fields['baseline']+'/metrics.json',
                         'coverage':'Large class table retained locally; not all class values were sent.'}
                declared['observations'].append({'id':'O-class-metrics','statement':json.dumps(class_report,ensure_ascii=False),
                                                'provenance':fields['baseline']+'/metrics.json'})
            for observation in declared['observations']:
                observation['verification']='저장된 실험 기록에서 읽음. 향후 개선 효과를 검증한 근거는 아님.'
            proposals._write(path, {'id':key,'competition':competition,'origin':'researcher','status':'proposed',
                'baseline':fields['baseline'],'planning_trial':planning,'revision':revision,'personal_input_revision':personal_revision,
                'declared':declared,'request_fields':fields,'research_direction':(draft['fields']['question'] or brief['suggested_direction']) if brief else None,
                'topic_id':topic, 'parent_proposal':parent['id'] if parent else None,'relation':relation,
                'context_version':(brief or {}).get('context_version',1),'mode':'autonomous' if brief else 'manual','attachment_names':[item['name'] for item in attachments],'created_at':now_iso(),
                **({'search_context_key':search_key, 'followup_of':followup_of} if brief else {})})
        draft['last_proposal'] = key
        save_json_atomic(draft_path(competition), draft)
        return key, draft


def validate_manual_context(record):
    if manual_revision(record['competition'],record['planning_trial']) != record.get('personal_input_revision'):
        raise ValueError('요청 후 다음 회차 설정·데이터가 바뀌었습니다. 최신 조건으로 새 요청을 작성하세요.')


def adopt_manual(competition, key):
    from .personal_plan_update import gate_for
    gate = gate_for(competition)
    if not gate.acquire(blocking=False):
        raise ValueError('실험 설정과 계획 갱신이 끝난 뒤 채택하세요.')
    try:
        return _adopt_manual_locked(competition,key)
    finally:
        gate.release()


def _adopt_manual_locked(competition, key):
    record = load_json(proposals.proposal_path(competition,key))
    target = record['planning_trial']
    if target != target_trial(competition):
        raise ValueError('적용 대상 회차가 바뀌었습니다. 최신 조건으로 검토하세요.')
    proposals._adoption_input(record,competition,target)
    from .trial_artifacts import read_trial_json, trial_artifact_path
    plan = read_trial_json(trial_dir(competition,target),'demo_experiment_plan.json')
    if not plan:
        raise ValueError('다음 회차 기본 계획을 먼저 생성하세요.')
    if plan.get('paper_proposal_id') not in (None,key):
        raise ValueError('다른 논문 제안이 연결돼 있습니다. 기존 제안을 먼저 확인하세요.')
    path = trial_artifact_path(trial_dir(competition,target),'demo_experiment_plan.json')
    previous = path.read_bytes()
    try:
        save_json_atomic(path,{**plan,'paper_proposal_id':key})
        proposals.select_candidate(competition,key,'adopt')
        selected = load_json(proposals.proposal_path(competition,key))
        if selected.get('selection')!='adopt':
            raise ValueError(selected.get('adoption_error') or '채택 조건을 확인하세요.')
    except Exception:
        path.write_bytes(previous)
        raise
