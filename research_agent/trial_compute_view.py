"""Model performance and compute, per trial -- measured, not estimated.

contract_execution.py used to record only the whole trial's wall-clock
duration; nothing about the model itself (parameter count, inference time,
peak memory) was measured anywhere, so "this trial scored higher" and "this
trial's model got three times bigger" were indistinguishable. The numbers
here come from execution_core's observation journal (parameter_count,
inference_seconds, peak_memory_bytes in pipeline_summary.json -- see
execution_core/observation.py), read from each trial's own attempt
directory so an older trial's row never picks up a newer trial's numbers
(see execution_progress_view._pipeline_summary for why that matters).
A measurement execution_core could not take (FLOPs, a model with no
`.parameters()`) is shown as "미측정", never guessed.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any
import ast
import math

from .cli_app import load_json
from .paths import experiment_dir


def render_model_compute(experiment: str, *, container_id: str = "model-compute-panel") -> str:
    trials = _trials_with_compute(experiment)
    if not trials:
        return ""
    representatives = _representatives(trials)
    rows = "".join(_row(trial, representative=trial['trial_id'] in representatives) for trial in trials)
    return f"""
      <section class="panel model-compute-panel" id="{escape(container_id)}">
        <div class="panel-head"><h2>모델별 성능·연산량</h2></div>
        <div class="model-compute-controls"><label>보기 <select data-model-compute-mode><option value="representative">모델별 대표 결과</option><option value="all">전체 회차</option></select></label>
        <label><input type="checkbox" data-model-compute-extra> 연산량 표시</label></div>
        <p class="hint">같은 모델 구조·평가 조건에서 주 지표가 가장 좋은 회차입니다. 점수와 시간은 해당 회차의 실측값이며, 다른 평가 조건은 구분합니다. 대표 {len(representatives)}개 · 전체 {len(trials)}회차</p>
        <div style="overflow-x:auto">
        <table class="model-compute-table">
          <thead><tr><th>모델</th><th>회차</th><th>주 지표</th><th>학습 시간</th><th data-compute-extra hidden>파라미터 수</th><th data-compute-extra hidden>추론 시간</th><th data-compute-extra hidden>최고 메모리</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
        </div>
      </section>
"""


_ATTEMPT_STATUS_LABEL = {
    "failed": "실패", "blocked_constant_predictor": "중단 (상수 예측)",
    "blocked": "중단", "running": "실행 중",
}


def _row(trial: dict[str, Any], *, representative=False) -> str:
    summary = trial["pipeline_summary"]
    condition = _condition_text(trial)
    return (
        f'<tr class="{escape(_row_class(trial))}" data-compute-row data-representative="{str(representative).lower()}"{ "" if representative else " hidden"} title="{escape(condition)}">'
        f"<td>{escape(trial.get('model_label') or str(summary.get('class_name') or '미확인'))}<small style=\"display:block;color:var(--muted)\">{escape(trial.get('condition_label',''))}</small>"
        + (f'<button type="button" class="secondary" data-view-class-trial="{escape(trial["trial_id"])}" style="font-size:11px;padding:3px 8px;margin-top:5px">클래스별 성능</button>' if trial.get('has_class_report') else '') + '</td>'
        f"<td>{escape(trial['trial_id'])}</td>"
        f"<td>{_score_cell(trial)} <small>{escape(trial.get('metric',''))} {'↓' if trial.get('objective')=='minimize' else '↑'}</small></td>"
        f"<td>{_seconds(summary.get('fit_seconds'))}</td>"
        f"<td data-compute-extra hidden>{_count(summary.get('parameter_count'))}</td>"
        f"<td data-compute-extra hidden>{_seconds(summary.get('inference_seconds'))}</td>"
        f"<td data-compute-extra hidden>{_memory(summary.get('peak_memory_bytes'))}</td></tr>"
    )


def _row_class(trial: dict[str, Any]) -> str:
    return "model-compute-row" if trial.get("attempt_status") == "completed" else "model-compute-row-failed"


def _score_cell(trial: dict[str, Any]) -> str:
    status = trial.get("attempt_status")
    if status != "completed":
        # This row's model/compute come from the latest attempt, which did not
        # finish -- the trial's metrics.json (if present) is necessarily from
        # an *earlier* attempt's different model, so showing it here would
        # attach the wrong model's score to this one. Say why instead of
        # reusing a number that belongs to a different run.
        return escape(_ATTEMPT_STATUS_LABEL.get(str(status), str(status) or "미확인"))
    return _number(trial.get("cv_score"))


def _condition_text(trial: dict[str, Any]) -> str:
    summary = trial["pipeline_summary"]
    parts = []
    python = summary.get("python")
    if python:
        parts.append(f"환경: {python}")
    n = summary.get("n_inference_samples")
    if n is not None:
        parts.append(f"추론 샘플 {n}개")
    device = summary.get("device")
    if device:
        parts.append(f"장치: {device}")
    return " · ".join(parts) or "측정 조건 미확인"


def _count(value: Any) -> str:
    return f"{value:,}" if isinstance(value, (int, float)) else "미측정"


def _seconds(value: Any) -> str:
    if isinstance(value,(int,float)) and math.isfinite(value) and value >= 60:
        minutes, seconds = divmod(round(value),60)
        return f'{minutes}분 {seconds}초'
    return f"{value:.3f}초" if isinstance(value, (int, float)) else "미측정"


def _memory(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "미측정"
    return f"{value / (1024 * 1024):.1f} MB"


def _number(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def _trials_with_compute(experiment: str) -> list[dict[str, Any]]:
    trials = []
    for folder in sorted(experiment_dir(experiment).glob("trial_*")):
        observation = load_json(folder / "internal" / "execution_observation.json")
        attempt_directory = observation.get("attempt_directory")
        if not attempt_directory:
            continue
        pipeline_summary = load_json(Path(str(attempt_directory)) / "pipeline_summary.json")
        if not pipeline_summary.get("class_name"):
            continue
        attempt_status = str(observation.get("status") or "")
        metrics = load_json(folder / "metrics.json") if attempt_status == "completed" else {}
        from .personal_trial_context import comparison_key
        label, architecture = _architecture(folder, pipeline_summary, attempt_status)
        trials.append({
            "trial_id": str(metrics.get("trial_id") or metrics.get("trial") or folder.name),
            "pipeline_summary": pipeline_summary,
            "attempt_status": attempt_status,
            "cv_score": metrics.get("cv_score"),
            'metric': str(metrics.get('metric') or ''),
            'objective': metrics.get('objective') or 'maximize',
            'has_class_report': bool((metrics.get('classification_report') or {}).get('classes')),
            'model_label': label, 'architecture': architecture,
            'condition': comparison_key(experiment,folder.name,metrics) or ('unknown',folder.name),
        })
    conditions = {}
    for trial in trials:
        conditions.setdefault(repr(trial['condition']),len(conditions)+1)
    for trial in trials:
        trial['condition_label'] = f"평가 조건 {conditions[repr(trial['condition'])]}" if len(conditions)>1 else ''
    return trials


def _architecture(folder, summary, status):
    """Use the executed trial's snapshot, never today's shared workspace."""
    name = str(summary['class_name'])
    source = folder/'internal/code_snapshot/model.py'
    if status != 'completed' or not source.is_file():
        return name, ('unverified',folder.name)
    try:
        tree=ast.parse(source.read_text(encoding='utf-8'))
        classes={node.name:node for node in tree.body if isinstance(node,ast.ClassDef)}
        if name not in classes:return name, ('unverified',folder.name)
        pending=[name];seen=set();calls=set()
        while pending:
            current=pending.pop()
            if current in seen:continue
            seen.add(current)
            for node in ast.walk(classes[current]):
                if not isinstance(node,ast.Call):continue
                call=ast.unparse(node.func)
                if call in classes:pending.append(call)
                if call.startswith(('nn.','torch.nn.')):calls.add(call.split('.')[-1])
        families=[]
        if 'stgcn' in name.lower() or any('stgcn' in item.lower() for item in seen):families.append('ST-GCN')
        if any('Transformer' in call or 'MultiheadAttention' in call for call in calls):families.append('Transformer')
        if any(call in {'LSTM','GRU','RNN'} for call in calls):families.extend(sorted(calls & {'LSTM','GRU','RNN'}))
        return ' + '.join(families) or name, (name,tuple(sorted(calls)))
    except (OSError,SyntaxError,ValueError):return name, ('unverified',folder.name)


def _representatives(trials):
    best={}
    for trial in trials:
        score=trial.get('cv_score')
        if trial.get('attempt_status')!='completed' or not isinstance(score,(float,int)) or isinstance(score,bool) or not math.isfinite(score):continue
        key=(trial['architecture'],repr(trial['condition']),trial['metric'],trial['objective'])
        previous=best.get(key)
        if previous is None or (score < previous['cv_score'] if trial['objective']=='minimize' else score > previous['cv_score']):best[key]=trial
    return {trial['trial_id'] for trial in best.values()}
