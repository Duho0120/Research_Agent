"""Trial-owned evaluation intent, actual measurements and guarded differences."""
from __future__ import annotations
import math
from html import escape
from .cli_app import load_json
from .paths import experiment_dir
from .personal_trial_context import best_comparable, frozen_context, comparison_read_scope
from .evaluation_settings import canonical, direction


def _number(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else '미측정'


def _snapshot(trial, experiment):
    snapshot = trial.get('evaluation_display')
    if not snapshot:
        frozen = frozen_context(experiment, trial['trial_id'])
        snapshot = (frozen or {}).get('profile', {}).get('evaluation_display')
    if snapshot:
        return snapshot, False
    # Never infer past intent or class definitions from today's editable settings.
    return {'primary': {'key': canonical(trial.get('metric', 'unknown')), 'objective': trial.get('objective', 'maximize')},
            'additional': [], 'focus_classes': [], 'class_metrics': []}, True


def _measure(trial, key, label=None):
    if not trial:
        return None
    if label is not None:
        return (trial.get('classification_report', {}).get('classes', {}).get(str(label), {})).get(key)
    if key == canonical(trial.get('metric', 'unknown')):
        return trial.get('cv_score')
    for mapping in (trial, trial.get('metrics', {}), trial.get('classification_report', {})):
        for name, value in mapping.items():
            if canonical(name) == key and isinstance(value, (int, float)):
                return value
    return None


def _completed_trials(experiment):
    result = []
    for folder in sorted(experiment_dir(experiment).glob('trial_*')):
        metrics = load_json(folder / 'metrics.json')
        if metrics and isinstance(metrics.get('cv_score'), (int, float)):
            result.append({**metrics, 'trial_id': str(metrics.get('trial_id') or metrics.get('trial') or folder.name)})
    return result


def render_class_comparison(experiment, *, container_id='class-comparison-panel'):
    with comparison_read_scope():
        return _render_class_comparison(experiment, container_id=container_id)


def _render_class_comparison(experiment, *, container_id):
    trials = _completed_trials(experiment)
    if not trials:
        return ''
    options = ''.join(f'<option value="{escape(t["trial_id"])}"'+(' selected' if t is trials[-1] else '')+f'>{escape(t["trial_id"])}</option>' for t in trials)
    blocks = ''.join(_block(experiment, t, trials, t is trials[-1]) for t in trials)
    return f'<section class="panel class-comparison-panel" id="{escape(container_id)}"><div class="panel-head"><h2>평가 비교</h2><label class="class-comparison-select-label">회차 선택 <select data-class-comparison-select>{options}</select></label></div>{blocks}</section>'


def _block(experiment, trial, trials, latest):
    display, legacy = _snapshot(trial, experiment)
    baseline_ref = best_comparable(experiment, trial['trial_id'], trial)
    baseline = next((t for t in trials if baseline_ref and t['trial_id'] == baseline_ref['trial_id']), None)
    selected_note = f'<strong>표시 회차: {escape(trial["trial_id"])}</strong><br>'
    note = selected_note + (f'기준 회차: <strong>{escape(baseline["trial_id"])}</strong> (같은 평가 조건 중 주 지표 최고 점수)' if baseline else
            '같은 평가 조건의 이전 회차가 없습니다. 조건 변경 또는 기록 부족으로 증감을 비교·개선으로 해석하지 않습니다.')
    from execution_core.progress_metadata import clean_label_names
    names = clean_label_names(trial.get('class_label_names') or
                              (frozen_context(experiment,trial['trial_id']) or {}).get('profile',{}).get('class_label_names') or {})
    report = trial.get('classification_report') or {}
    rows = []
    selected = []
    for spec in [display['primary'], *display.get('additional', [])]:
        if spec['key'] not in selected:
            rows.append(_row(trial, baseline, spec, spec['key'] + (' · 주 지표' if not selected else '')))
            selected.append(spec['key'])
    for focus in display.get('focus_classes', []):
        label = next((key for key,value in names.items() if value == focus), str(focus))
        for spec in display.get('class_metrics', []):
            # A changed class definition cannot yield an interpreted delta.
            same_names = not baseline or names == clean_label_names(baseline.get('class_label_names') or {})
            rows.append(_row(trial, baseline if same_names else None, spec, f'{names.get(label, focus)} · {spec["key"]}', label))
    legacy_note = '<p class="hint">이 회차에는 평가 표시 설정이 기록되지 않아 당시 주 지표만 핵심 항목으로 표시합니다. 클래스 이름 미기록 시 라벨 ID를 표시합니다.</p>' if legacy else ''
    detail_rows = []
    excluded = {'cv_score', 'personal_settings_revision', 'schema_version'}
    for key,value in trial.items():
        if key not in excluded and isinstance(value, (float,int)) and not isinstance(value,bool):
            detail_rows.append(f'<tr><td>{escape(key)}</td><td>{_number(value)}</td></tr>')
    for key,value in {**(trial.get('metrics') or {}), **{k:v for k,v in report.items() if isinstance(v,(int,float))}}.items():
        if isinstance(value, (float,int)):
            detail_rows.append(f'<tr><td>{escape(str(key))}</td><td>{_number(value)}</td></tr>')
    class_rows = ''.join(f'<tr><td>{escape(names.get(str(label), "클래스 " + str(label)))}</td><td>{_number(v.get("f1"))}</td><td>{_number(v.get("precision"))}</td><td>{_number(v.get("recall"))}</td><td>{escape(str(v.get("support", "-")))}</td></tr>' for label,v in report.get('classes',{}).items())
    classes = f'<h3>클래스별 실제 측정값</h3><table><thead><tr><th>클래스</th><th>F1</th><th>Precision</th><th>Recall</th><th>검증 샘플</th></tr></thead><tbody>{class_rows}</tbody></table>' if class_rows else ''
    class_specs = display.get('class_metrics') or [{'key':'f1','objective':'maximize'}]
    class_overview = ''
    if report.get('classes'):
        headers = ''.join(f'<th>{escape(spec["key"])} {"↓" if spec.get("objective",direction(spec["key"]))=="minimize" else "↑"}</th>' for spec in class_specs)
        visible_rows = ''.join('<tr><td>'+escape(names.get(str(label),'클래스 '+str(label)))+'</td>'+
            ''.join('<td>'+_number(values.get(spec['key']))+'</td>' for spec in class_specs)+
            '<td>'+escape(str(values.get('support','—')))+'</td></tr>' for label,values in report['classes'].items())
        class_overview = f'<section class="class-performance-overview"><h3>클래스별 성능</h3><table><thead><tr><th>클래스</th>{headers}<th>검증 샘플</th></tr></thead><tbody>{visible_rows}</tbody></table></section>'
    details = f'<details data-evaluation-detail="measured"><summary>상세 보기 · 전체 측정값과 혼동행렬</summary><table><tbody>{"".join(detail_rows)}</tbody></table>{classes}{_confusion_matrix_html(report,names)}</details>'
    return f'<div data-compare-trial="{escape(trial["trial_id"])}"'+('' if latest else ' hidden')+f'><p>{note}</p>{legacy_note}<table class="class-comparison-table"><thead><tr><th>평가 항목</th><th>개선 방향</th><th>측정값</th><th>기준 값</th><th>Δ (현재 − 기준)</th><th>해석</th></tr></thead><tbody>{"".join(rows)}</tbody></table>{class_overview}{details}</div>'


def _row(trial, baseline, spec, title, label=None):
    key = spec['key']; objective = spec.get('objective', direction(key))
    current = _measure(trial, key, label); previous = _measure(baseline, key, label)
    valid = all(isinstance(v,(int,float)) and math.isfinite(v) for v in (current,previous))
    delta = current-previous if valid else None
    interpretation = '비교 불가' if delta is None else '동일' if abs(delta)<1e-9 else '개선' if (delta>0)==(objective=='maximize') else '하락'
    text = f'{delta:+.4f}' if delta is not None else '—'
    return f'<tr><td>{escape(title)}</td><td>{"낮을수록 좋음" if objective=="minimize" else "높을수록 좋음"}</td><td>{_number(current)}</td><td>{_number(previous)}</td><td>{text}</td><td>{interpretation}</td></tr>'


def _confusion_matrix_html(report: dict[str, Any], names: dict[str, str]) -> str:
    labels = report.get("labels")
    matrix = report.get("confusion_matrix")
    if not isinstance(labels, list) or not isinstance(matrix, list) or not labels or len(matrix) != len(labels):
        return ""
    header = "".join(f"<th>{escape(names.get(str(label), f'클래스 {label}'))}</th>" for label in labels)
    body = "".join(
        f"<tr><th>{escape(names.get(str(labels[row_index]), f'클래스 {labels[row_index]}'))}</th>"
        + "".join(f"<td>{escape(str(value))}</td>" for value in row)
        + "</tr>"
        for row_index, row in enumerate(matrix)
    )
    return (
        '<details class="class-confusion-matrix"><summary>혼동행렬</summary>'
        '<p class="hint">행: 실제 클래스 · 열: 예측 클래스</p>'
        f'<table><thead><tr><th></th>{header}</tr></thead><tbody>{body}</tbody></table></details>'
    )


