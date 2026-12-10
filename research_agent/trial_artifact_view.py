"""Local-only document annotations; never rewrite an experiment artifact."""
import re
from pathlib import PurePosixPath

from .paths import project_root, trial_dir
from .trial_change_summary import TrialChangeSummaries


NOTICE = '초록색은 이번 변경, 일반 글씨는 유지된 내용입니다.'
PLAN_FILES = {'01_plan.ko.md', 'demo_experiment_plan.md', 'next_experiment.md'}
STRUCTURE_FILES = {'02_pipeline_structure.ko.md'}
CHANGE_HEADINGS = {'이번회차변경', '변경내용', '변경사항', '이번실험변경', 'thistrialchanges', 'changes', 'proposedchanges'}
STAGES = {
    'model_family': {'모델정의', '모델구성', '모델'},
    'model_hyperparameters': {'학습', '모델정의', '모델구성'},
    'hyperparameter_tuning': {'학습', '모델정의', '모델구성'},
    'training': {'학습', '학습곡선'}, 'execution_environment': {'준비', '실행환경'},
    'preprocessing': {'전처리'}, 'data_loading': {'데이터로드', 'dataset/dataloader'},
    'loss_objective': {'손실함수와목표정의', '손실함수', '학습'},
    'feature_engineering': {'피처생성', '입력특성'},
    'feature_representation': {'피처생성', '입력특성'},
    'scoring_logic': {'검증분리/cv', '검증및이번회차평가'},
    'validation': {'검증분리/cv', '검증및이번회차평가'},
}


def _heading(line):
    match = re.match(r'^(#{1,6})\s+(.+)', line)
    if not match:
        return None
    title = re.sub(r'^\d+[.)]\s*', '', match[2]).casefold()
    return len(match[1]), re.sub(r'\s+', '', title)


def _preserved(line):
    return bool(re.search(r'유지|보존|변경하지|고정|unchanged|preserv|\bkeep\b', line, re.I))


def _informational(line):
    label = re.sub(r'^\s*[-*]+\s*', '', line).split(':', 1)[0].split('：', 1)[0].strip('* ')
    return bool(re.match(r'근거|주의|사전|기준|성공|실패|후보 설명|History|Basis|Prerequisite|Baseline Caution', label, re.I))


def _sections(text):
    sections = {}
    active = None
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith('```'):
            fenced = not fenced
        heading = _heading(line) if not fenced else None
        if heading:
            active = heading[1]
            sections.setdefault(active, set())
        elif active:
            sections[active].add(line.strip())
    return sections


def annotate_lines(content, *, kind, base_content, axis, observed, has_base):
    base_sections = _sections(base_content)
    result = []
    active = None
    active_level = 0
    fenced = False
    for line in content.splitlines(keepends=True):
        heading = _heading(line) if not fenced else None
        if heading:
            level, title = heading
            if level <= (2 if kind == 'plan' else 3) or level <= active_level or not active:
                active = title
                active_level = level
        eligible = False
        if has_base and not fenced:
            if kind == 'plan':
                eligible = active in CHANGE_HEADINGS and not _informational(line) and not _preserved(line)
            elif observed:
                target = STAGES.get(axis.partition(':')[0], set())
                eligible = active in target and active in base_sections
                eligible = eligible and not re.search(r'점수|score|precision|recall|\bf1\b', line, re.I)
                eligible = eligible and not re.match(r'^\s*-\s*(역할|입력|출력|관련 코드)\s*:', line)
                eligible = eligible and not _preserved(line)
            eligible = eligible and bool(line.strip()) and line.strip() not in base_sections.get(active, set())
            # A heading labels the whole stage, including unchanged contents.
            eligible = eligible and not heading and not line.strip().startswith('```')
        result.append({'text': line, 'changed': bool(eligible)})
        if line.strip().startswith('```'):
            fenced = not fenced
    return result


def artifact_view(payload):
    path = PurePosixPath(str(payload.get('path', '')).replace('\\', '/'))
    parts = path.parts
    if len(parts) < 4 or parts[0] not in {'experiments', 'runs'}:
        return None
    competition, trial = parts[1:3]
    if not re.fullmatch(r'[A-Za-z0-9_-]+', competition) or not re.fullmatch(r'trial_\d+', trial):
        return None
    if path.name in PLAN_FILES:
        kind = 'plan'
    elif path.name in STRUCTURE_FILES:
        kind = 'structure'
    else:
        return None
    summary = TrialChangeSummaries(competition).get(trial)
    if not summary:
        return None
    base = summary['code_base_trial_id']
    base_content = ''
    if base:
        base_file = trial_dir(competition, base) / 'user_view' / ('01_plan.ko.md' if kind == 'plan' else '02_pipeline_structure.ko.md')
        if parts[0] == 'runs':
            archived_base = project_root() / 'runs' / competition / base / path.name
            if archived_base.is_file():
                base_file = archived_base
        try:
            base_content = base_file.read_text(encoding='utf-8-sig')
        except OSError:
            pass
    content = payload.get('content') or ''
    lead = summary['detail'] if kind == 'structure' and summary['observed'] and base else None
    note = ''
    if not base:
        note = '비교할 코드 기준이 없는 회차입니다.'
    elif kind == 'structure' and not summary['observed']:
        note = '실제 적용이 확인되지 않은 내용은 강조하지 않습니다.'
    return {'notice': NOTICE, 'kind': kind, 'code_base_trial_id': base,
            'context': '변경 예정' if kind == 'plan' else '실행 기록 기준',
            'lead': lead, 'note': note,
            'lines': annotate_lines(content, kind=kind, base_content=base_content,
                                    axis=summary['axis_id'], observed=summary['observed'], has_base=bool(base))}
