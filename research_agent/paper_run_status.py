"""Read-only request health. Process activity and approval are separate states."""
import json
import sqlite3
from datetime import datetime,timezone,timedelta
from pathlib import Path
from .paper_review_bridge import review_root


def service_record(competition,key):
    root=review_root()
    if root is None:return {}
    db=root/competition/'knowledge.sqlite3'
    if not db.is_file():return {}
    try:
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=1) as con:
            row=con.execute("SELECT payload FROM records WHERE kind='paper_run' AND id=?",(key,)).fetchone()
        return json.loads(row[0]) if row else {}
    except (OSError,ValueError,sqlite3.Error):return {}


def reason_code(reason):
    text=str(reason or '').lower()
    if ('input' in text and ('byte limit' in text or '크기' in text)) or ('입력' in text and ('크기' in text or '상한' in text)) or '필수 연구 조건' in text:return 'input_limit'
    if 'budget' in text or '예산' in text:return 'budget_limit'
    if 'credential' in text or '모델 설정' in text or 'api_key' in text:return 'credentials'
    if 'context' in text or '조건' in text:return 'context_changed'
    return 'needs_inspection'


def health(record):
    run=service_record(record['competition'],record.get('request_id',''))
    status=run.get('status') or record.get('status') or 'proposed'
    preflight=record.get('preflight') or {}
    reason=run.get('reason') or record.get('error') or ''
    code=(record.get('diagnostic') or {}).get('code') or (reason_code(reason) if status in {'needs_input','needs_budget','needs_recovery','failed','needs_recheck'} else None)
    owner=record.get('worker_pid')
    active=False
    if owner and status in {'running','ready'}:
        from .cli_app import process_is_running
        active=process_is_running(int(owner))
    if status=='running' and not active:code='uncertain_execution'
    from .paper_runtime_policy import remaining
    cost=remaining(run.get('operation_id')) if run else {}
    resumable=status=='paused' or (status=='needs_input' and code=='credentials') or status=='needs_budget'
    if status=='needs_budget':
        from .paper_runtime_policy import remaining
        budget=remaining(run.get('operation_id'))
        resumable=bool(budget.get('ready') and preflight.get('maximum_krw') is not None and budget.get('remaining_krw',0)>=float(preflight['maximum_krw']))
    if status=='needs_input' and code=='credentials':
        import os
        from .local_credentials import credentials_status
        resumable=bool(os.environ.get('OPENAI_API_KEY') or credentials_status().get('openai_api_key'))
    if record.get('research_hold'):resumable=False
    return {'held':bool(record.get('research_hold')),'status':status,'stage':record.get('worker_stage') if active else run.get('stage'),
        'reason':reason,'code':code,'active':active,'resumable':resumable,
        'input_bytes':preflight.get('input_bytes'),'input_limit':preflight.get('input_limit',60000),
        'estimated_maximum_krw':preflight.get('maximum_krw'),'policy':record.get('policy') or {},
        'api_calls':cost.get('api_calls'),'committed_krw':cost.get('committed_krw'),
        'updated_at':record.get('worker_updated_at') or (run.get('journal') or [{}])[-1].get('started_at')}


def activity(competition,key=''):
    from .paper_proposal import proposal_path
    from .cli_app import load_json
    if key:
        record=load_json(proposal_path(competition,key))
        return health(record) if record else {'active':False,'status':'unknown'}
    return {'active':False,'status':'none'}


STAGES={'lookup':'실험 기록·기존 지식 조회','assess':'기존 근거 검토','search_prepare':'검색 조건 준비','search_queries':'검색어 구성',
 'search_discover':'논문 후보 탐색','search_screen':'후보 선별','search_acquire':'원문 확보','identity':'논문 신원 확인','context':'논문 맥락 검토',
 'deep':'원문 근거 분석','ideas':'개선 아이디어 도출','critique':'아이디어 한계 검토','select_plan':'아이디어 선정','synthesize':'다중 논문 교차 종합','change':'적용 조건 정리',
 'plan':'실험 검토안 작성','plan_review':'검토안 점검','wiki':'지식 정리','publish':'승인된 지식 반영','finish':'검색 정리'}


def label(state):
    if state.get('active'):return '진행 중 · '+STAGES.get(state.get('stage'),'논문 작업')
    if state.get('held'):return '보류'
    if state.get('code')=='input_limit':return '입력 구성 수정 필요'
    if state.get('code')=='uncertain_execution':return '중단 상태 확인 필요'
    return {'proposed':'검색 준비 대기','paused':'일시 중단','needs_input':'설정 확인 필요','needs_budget':'예산 확인 필요',
      'awaiting_external_approval':'외부 조사 승인 대기','awaiting_review':'검색 결과 검토 대기','completed':'검색 완료',
      'completed_reused':'기존 검토 결과 재사용','needs_recheck':'실험 조건 재확인','needs_recovery':'중단 상태 확인 필요',
      'failed':'검색 중단','no_sources':'확보한 원문 없음','no_transfer':'적용 후보 없음','held':'보류','skipped':'건너뜀'}.get(state.get('status'),'기록 확인')
