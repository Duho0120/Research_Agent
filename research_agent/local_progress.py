"""Read-only desktop progress, including honest summaries of pre-journal trials."""
from __future__ import annotations

import ast
from copy import deepcopy
from html import escape
from pathlib import Path
import re

from bs4 import BeautifulSoup
from .cli_app import loop_state_path
from .paths import competition_dir, experiment_dir, trial_dir
from .execution_progress_view import render_execution_progress, _read_json

LABELS = {'planned':'예정','completed':'완료','started':'진행 중','unknown':'미기록',
          'recorded':'기록 확인','reported':'모델 코드 보고','failed':'실패','skipped':'해당 없음'}
ACTIVE = {'running','starting','resuming'}
PHASES = {'planning':'첫 계획 작성','revising_plan':'계획 갱신','planning_next':'다음 계획 작성',
          'checking_execution_environment':'실행 환경 점검',
          'investigating_failure':'오류 원인 조사','recovering_failure':'오류 복구·재검증',
          'coding':'모델 코드 작성','writing_model':'모델 코드 작성','initializing_data_loader':'데이터 로더 준비',
          'validating_profile':'실행 조건 확인','executing':'파이프라인 실행',
          'validating_execution_facts':'실행 결과 확인','analyzing_result':'결과 분석','organizing_artifacts':'결과 정리'}


def _trial_json(folder, name):
    return _read_json(folder/'internal'/name) or _read_json(folder/name)


def _number(value):
    import math
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _row(stage,label,status,text):
    return (f'<tr data-stage="{stage}" data-stage-status="{status}"><td>{label}</td>'
            f'<td><span class="execution-stage-badge execution-stage-{status}">{LABELS.get(status,status)}</span></td>'
            f'<td>{escape(str(text))}</td></tr>')


def _seconds(value):
    if not _number(value) or value<0: return '시간 미기록'
    minutes,seconds=divmod(max(0,value),60)
    return f'{int(minutes)}분 {seconds:.1f}초' if minutes else f'{seconds:.3f}초'


def _next_row(experiment,trial,loop):
    following=f'trial_{int(trial[6:])+1:03}'
    folder=trial_dir(experiment,following)
    plan=_trial_json(folder,'demo_experiment_plan.json')
    if loop.get('status') in ACTIVE and loop.get('phase') in {'planning_next','revising_plan'}:
        if loop.get('next_trial')==following or loop.get('current_trial')==trial:
            return _row('next_plan','다음 계획','started',f'{int(following[6:])}회차 계획 작성 중')
    if plan.get('status')=='ready' or (folder/'next_experiment.md').is_file():
        return _row('next_plan','다음 계획','recorded',f'{int(following[6:])}회차 계획이 저장돼 있습니다. 실행 여부는 실험 제어에서 선택합니다.')
    return _row('next_plan','다음 계획','planned','다음 회차 계획 기록이 아직 없습니다.')


def _console(section):
    """Keep the existing dark log frame; replace technical jargon with evidence."""
    phase=section.select_one('.progress-current-phase') or section.select_one('.execution-progress-attempt')
    status=phase.get_text(' ',strip=True) if phase else '기록 확인'
    trial=section.get('data-progress-trial','trial_000')
    lines=['진행 상태:',f'{int(trial[6:])}회차 · {status}']
    note=section.select_one('.progress-history-note')
    if note:lines.append('※ 기존 회차: 저장된 기록만 표시하며, 당시 수집하지 않은 값은 미기록으로 남깁니다.')
    failure=section.select_one('.progress-failure-note')
    if failure:lines.append(failure.get_text(' ',strip=True))
    heading='\n'.join(lines)+'\n\n최근 진행 로그:\n'
    rows=list(section.select('tbody tr[data-stage]'))
    rank={'started':0,'failed':1,'completed':2,'recorded':2,'reported':2,'unknown':3,'planned':4,'skipped':5}
    rows=sorted(enumerate(rows),key=lambda pair:(rank.get(pair[1].get('data-stage-status'),3),-pair[0]))
    output=[]
    for _,row in rows:
        cells=row.select('td');state=row.get('data-stage-status','unknown')
        if len(cells)!=3 or state in {'planned','skipped'}:continue
        label=cells[0].get_text(' ',strip=True);evidence=cells[2].get_text(' ',strip=True)
        if evidence=='실행 중':evidence='처리 중입니다.'
        if row.get('data-stage')=='evaluation':evidence=evidence.replace('macro_f1','Macro-F1')
        output.append(f'<span data-stage="{row["data-stage"]}" data-stage-status="{state}">'
                      +escape(f'- [{LABELS.get(state,state)}] {label} · {evidence}')+'</span>')
        if row.get('data-stage')=='training':
            progress=section.select_one('.execution-progress-training')
            if progress:output.append('<span class="execution-progress-training">'+escape('  '+progress.get_text(' ',strip=True))+'</span>')
    if not output:output=[escape('- 다음 작업의 실제 실행 기록을 기다리고 있습니다.')]
    timeline=section.select_one('.execution-task-timeline')
    if timeline:
        output=[str(node) for node in timeline.find_all(['span'],recursive=False)] or [escape('실제 작업 시작 기록을 기다리고 있습니다.')]
    attrs=' '.join(f'{key}="{escape(str(value))}"' for key,value in section.attrs.items() if key.startswith('data-'))
    return (f'<section class="progress-panel execution-progress-panel" {attrs}>'
            '<h2><span class="progress-terminal-mark" aria-hidden="true">›_</span>진행 로그</h2>'
            '<pre class="research-progress-log">'+escape(heading)+(''.join(output) if timeline else '\n'.join(output))+'</pre>'
            '</section>')


def _legacy(experiment,trial,loop):
    folder=trial_dir(experiment,trial);metrics=_read_json(folder/'metrics.json')
    run=_trial_json(folder,'workspace_run.json'); executed=run.get('trial') or {}
    split=metrics.get('split') or executed.get('split') or {}
    n_train=metrics.get('n_train',executed.get('n_train'));n_holdout=metrics.get('holdout_count',executed.get('holdout_count'))
    active=loop.get('status') in ACTIVE and (loop.get('current_trial') or loop.get('next_trial'))==trial
    run_failed=run.get('status') in {'failed','blocked','blocked_constant_predictor','invalid_artifacts','incomplete_artifacts'}
    failed=(loop.get('status')=='failed' and loop.get('current_trial')==trial) or run_failed
    state='running' if active else 'failed' if failed else 'completed' if metrics else 'recorded' if run else 'planned'
    rows=[]
    counts=f'기록된 학습 {n_train if n_train is not None else "미확인"} / 검증 {n_holdout if n_holdout is not None else "미확인"} 샘플'
    rows.append(_row('data_loading','데이터 확인','recorded' if n_train is not None else 'unknown',
                     counts if n_train is not None else '이 회차의 파일별 로딩·제외 내역은 수집되지 않았습니다.'))
    strategy={'predefined':'고정 분할','random':'무작위 분할','chronological':'시간순 분할'}.get(split.get('strategy'),split.get('strategy'))
    split_text=(f'{strategy} · seed {split.get("seed", "미기록")} · 검증 지문 {split.get("fingerprint", "미기록")}. 그룹 중복 검사 결과는 미기록입니다.'
                if strategy else '이 회차의 분할 방식·그룹 검사 기록이 없습니다.')
    rows.append(_row('data_split_cv','학습·검증 분할','recorded' if split else 'unknown',split_text))
    rows.append(_row('preprocessing','샘플 구성·전처리','unknown','전처리 단계별 실행 이벤트가 없는 과거 회차입니다. 계획 내용으로 완료를 추정하지 않습니다.'))
    classes=[]
    source=folder/'internal/code_snapshot/model.py'
    if source.is_file():
        try: classes=[node.name for node in ast.walk(ast.parse(source.read_text(encoding='utf-8-sig'))) if isinstance(node,ast.ClassDef)]
        except (ValueError,SyntaxError,OSError): pass
    writing=active and loop.get('phase') in {'coding','writing_model'}
    text='모델 코드 작성 중' if writing else ('저장된 코드 정의: '+', '.join(classes[:6])+'. 실행 당시 모델 객체 기록은 없습니다.' if classes else '실행 당시 모델 식별 기록이 없습니다.')
    rows.append(_row('model_definition','모델 코드·준비','started' if writing else 'recorded' if classes else 'unknown',text))
    fit=metrics.get('fit_seconds',executed.get('fit_seconds'))
    rows.append(_row('training','학습','recorded' if _number(fit) else 'unknown',
                     f'측정된 학습 시간 {_seconds(fit)} · epoch·loss는 미기록' if _number(fit) else '학습 시간·epoch·loss가 기록되지 않았습니다.'))
    score=metrics.get('cv_score')
    direction={'maximize':'높을수록 좋음','minimize':'낮을수록 좋음'}.get(metrics.get('objective'),'개선 방향 미기록')
    metric={'macro_f1':'Macro-F1','accuracy':'정확도'}.get(metrics.get('metric'),metrics.get('metric','평가 지표'))
    text=f'{metric}: {score:.6f} · {direction}' if _number(score) else '검증 점수 기록이 없습니다.'
    if run_failed and _number(score):text+=' · 실행 시도 식별자 미기록: 최근 실패 기록과 이 점수를 같은 시도로 연결하지 않습니다.'
    rows.append(_row('evaluation','평가','recorded' if run_failed and _number(score) else 'completed' if _number(score) else 'unknown' if failed else 'planned',text))
    rows.append(_next_row(experiment,trial,loop))
    if not metrics and not run: rows=[]
    phase=PHASES.get(loop.get('phase'),'실행 상태 확인') if active else '저장된 실행 실패 기록' if failed else '완료된 평가 기록' if metrics else '실행 기록 확인 · 평가 점수 미기록' if run else '실행 전 계획'
    failure=run.get('failure') or {}
    detail=failure.get('error') or run.get('error') or loop.get('error') or ''
    error_note=('<p class="progress-failure-note">실패 원인: '+escape(str(detail).strip().splitlines()[-1][:500] if str(detail).strip() else '실행 실패 기록에 상세 원인이 남아 있지 않습니다.')+'</p>') if failed else ''
    return (f'<section class="progress-panel execution-progress-panel" data-attempt-status="{state}" data-history-summary="true">'
            f'<h2>실험 진행</h2><p class="execution-progress-attempt">{escape(phase)}</p>{error_note}'
            '<p class="progress-history-note">이 회차는 단계별 이벤트 수집 이전 기록입니다. 저장된 결과와 코드만 확인하며, 미기록 항목은 추정하지 않습니다.</p>'
            '<table class="execution-progress-table"><thead><tr><th>계획 단계</th><th>상태</th><th>실제 근거</th></tr></thead>'
            '<tbody>'+''.join(rows)+'</tbody></table>'
            '</section>')


def payload(experiment, selected='', attempt=''):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',experiment or '') or not (competition_dir(experiment)/'state.yaml').is_file():
        raise ValueError('등록된 실험을 선택하세요.')
    folders=sorted((folder for folder in experiment_dir(experiment).glob('trial_*')
                    if folder.is_dir() and re.fullmatch(r'trial_\d+',folder.name)),key=lambda folder:int(folder.name[6:]))
    allowed={folder.name:folder for folder in folders}
    loop=_read_json(loop_state_path())
    if loop.get('competition')!=experiment:loop={}
    if selected and selected not in allowed:raise ValueError('이 실험에 저장된 회차를 선택하세요.')
    active=loop.get('status') in ACTIVE
    current=loop.get('current_trial') or loop.get('next_trial') or loop.get('start_trial')
    completed=[folder.name for folder in folders if (folder/'metrics.json').is_file()]
    auto=(current if active and current in allowed else current if loop.get('status')=='failed' and current in allowed
          else completed[-1] if completed else folders[-1].name if folders else '')
    trial=selected or auto
    if not trial:return {'ok':True,'html':'<section class="progress-panel"><h2>실험 진행</h2><p>첫 계획을 등록하면 진행 내용을 확인할 수 있습니다.</p></section>','active':False}
    folder=allowed[trial]
    observation=_read_json(folder/'internal/execution_observation.json')
    attempts=[]
    for path in (folder/'internal/execution').glob('*/summary.json'):
        row=_read_json(path)
        if row.get('competition')==experiment and row.get('trial_id')==trial:
            attempts.append(row)
    attempts.sort(key=lambda row:row.get('started_at',''))
    if attempt:
        if not re.fullmatch(r'[a-f0-9]{12,32}',attempt) or attempt not in {row.get('attempt_id') for row in attempts}:
            raise ValueError('이 회차에 저장된 실행 시도를 선택하세요.')
        observation=next(row for row in attempts if row['attempt_id']==attempt)
    observation=deepcopy(observation)
    if observation and (observation.get('competition')!=experiment or observation.get('trial_id')!=trial):
        raise ValueError('회차와 실행 기록의 식별자가 다릅니다.')
    if observation.get('status')=='running' and loop.get('status') in {'failed','paused','stopped'} and current==trial:
        observation['status']='failed' if loop.get('status')=='failed' else 'interrupted'
        observation['last_event']={'details':{'failed_stage':'child_process','error':loop.get('error') or ('실험 중단 요청이 확인되었습니다.' if loop.get('status')!='failed' else '실험 프로세스가 실패 상태로 종료되었습니다.')}}
    from .workflow_progress import merge_observation
    observation=merge_observation(folder,observation,loop)
    html=render_execution_progress(experiment,trial,observation=observation) if observation else _legacy(experiment,trial,loop)
    soup=BeautifulSoup(html,'html.parser');section=soup.select_one('section');section['data-progress-trial']=trial
    section.h2.string='실험 진행'
    if active and (loop.get('current_trial') or loop.get('next_trial'))==trial:
        phase=PHASES.get(loop.get('phase'),'진행 상태 확인')
        suffix=' · 아래 표는 마지막 실행 시도의 기록입니다.' if observation and observation.get('status')!='running' else ''
        section.h2.insert_after(BeautifulSoup(f'<p class="progress-current-phase">현재 작업: {escape(phase+suffix)}</p>','html.parser'))
    return {'ok':True,'html':_console(section),'active':active,'trial':trial,'selected':selected,'attempt':attempt}
