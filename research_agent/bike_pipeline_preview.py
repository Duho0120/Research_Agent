"""Read-only pipeline preview, available only in the personal Bike Sharing UI."""
from __future__ import annotations

import csv
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlencode

from .paths import competition_dir, trial_dir
from .simple_yaml import load as load_yaml
from .trial_artifacts import read_trial_json
from .trial_user_view_effective import _stage_name
from .knowledge_graph_view import attach_knowledge_graph


COMPETITION = "bike-sharing-demand"
GROUPS = (
    ("데이터셋", ("imports_setup", "data_load", "data_split_cv")),
    ("전처리 · 피처", ("preprocessing", "feature_representation", "data_augmentation")),
    ("모델", ("model_definition", "loss_objective")),
    ("학습 · 설정", ("training", "training_curve", "model_checkpoint")),
    ("평가 · 제출", ("evaluation", "test_inference_output")),
)


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _items(value: Any) -> list:
    return value if isinstance(value, list) else []


def _applied_knowledge(structure: dict, metrics: dict, trial: str) -> dict:
    """Extract applied concepts, not stage nodes or historical trial variants."""
    stages = {s.get("id"): s for s in _items(structure.get("stages"))
              if isinstance(s, dict) and s.get("included")}
    def details(identifier):
        return _mapping(_mapping(stages.get(identifier)).get("structured_details"))
    nodes = []
    def add(identifier, name, groups, description, source, evidence, kind="method"):
        nodes.append({"id": identifier, "name": name, "groups": groups,
                      "description": description, "kind": kind,
                      "source": trial + " / " + source, "evidence": evidence})
    load = details("data_load")
    if load.get("target_column"):
        target = str(load["target_column"])
        add("target", "대여량 count 예측" if target == "count" else target + " 예측", [0],
            "각 관측의 " + target + " 값을 예측 대상으로 사용한다. 제출 ID는 " + str(load.get("id_column", "기록 없음")) + "이다.",
            "pipeline_structure.json · data_load", {"target_column": target, "id_column": load.get("id_column")})
    split = details("data_split_cv")
    method = metrics.get("validation_method") or split.get("method")
    if method:
        fraction = metrics.get("validation_fraction", split.get("test_size"))
        add("split", "시간순 검증 분할" if method == "time_order_split" else str(method), [0, 4],
            "시간 순서대로 학습 구간과 검증 구간을 나눈다." if method == "time_order_split" else "기록된 검증 분할 방식: " + str(method),
            "metrics.json · validation_method / pipeline_structure.json · data_split_cv",
            {"method": method, "validation_fraction": fraction, "order_by": metrics.get("order_by")})
    columns = _items(metrics.get("feature_columns")) or _items(details("feature_representation").get("final_feature_columns"))
    if columns:
        add("features", "시간·환경 피처" if "dt_dayofweek" in columns else "입력 피처 표현", [0, 1],
            "모델에 전달되는 입력은 " + ", ".join(str(c) for c in columns) + "이다.",
            "metrics.json · feature_columns / pipeline_structure.json · feature_representation", {"columns": columns})
    for identifier, pair, label in (("hour_cycle", ("hr_sin", "hr_cos"), "시간 주기 인코딩"),
                                     ("month_cycle", ("mon_sin", "mon_cos"), "월 주기 인코딩")):
        if all(column in columns for column in pair):
            add(identifier, label, [1, 2], "주기값을 sin·cos 두 피처로 표현해 모델 입력에 넣는다. 적용 피처: " + ", ".join(pair) + ".",
                "metrics.json · feature_columns", {"features": list(pair)})
    for step in _items(details("preprocessing").get("steps")):
        if not isinstance(step, dict):
            continue
        operation, params = step.get("operation"), _mapping(step.get("parameters"))
        if operation not in ("SimpleImputer", "StandardScaler"):
            continue
        median = operation == "SimpleImputer" and params.get("strategy") == "median"
        name = "중앙값 결측 대체" if median else "수치 표준화" if operation == "StandardScaler" else str(operation)
        add("impute" if operation == "SimpleImputer" else "scale", name, [1],
            ("결측값을 해당 피처의 중앙값으로 대체한다." if median else "수치 피처의 척도를 표준화한다." if operation == "StandardScaler" else "등록된 결측 대체 기법을 사용한다.")
            + (" 구조도에 적용 열 목록은 기록되지 않았다." if not step.get("columns") else ""),
            "pipeline_structure.json · preprocessing", step)
    model_params = _mapping(metrics.get("model_params"))
    estimator = _mapping(model_params.get("estimator"))
    model = estimator.get("type") or metrics.get("model_type") or details("model_definition").get("estimator")
    parameters = _mapping(estimator.get("params")) or _mapping(details("model_definition").get("parameters"))
    if model:
        add("estimator", "히스토그램 부스팅" if model == "HistGradientBoostingRegressor" else str(model), [2, 3],
            "실제 사용 모델은 " + str(model) + "이다. 이 노드는 적용된 모델 기법과 설정을 나타낸다.",
            "metrics.json · model_params / pipeline_structure.json · model_definition", parameters)
    if estimator and "n_estimators" in model_params and "bootstrap" in model_params:
        add("ensemble", "부트스트랩 앙상블" if model_params["bootstrap"] else "부분표본 앙상블", [2, 3],
            str(model_params["n_estimators"]) + "개 추정기를 결합한다. 표본 비율은 " + str(model_params.get("max_samples")) + "이다.",
            "metrics.json · model_params", {k: model_params.get(k) for k in ("n_estimators", "max_samples", "bootstrap", "random_state")})
    loss = parameters.get("loss")
    if loss:
        add("loss", str(loss).strip("'\"") + " 학습 손실", [2, 3],
            "모델 내부 학습 목적에 " + str(loss).strip("'\"") + " 손실을 사용한다. 최종 평가 지표와 구분해 읽는다.",
            "metrics.json · model_params.estimator.params / pipeline_structure.json · model_definition", {"loss": loss})
    if metrics.get("target_transform"):
        transform = str(metrics["target_transform"])
        add("target_transform", "log1p 목표 변환" if transform == "log1p" else transform + " 목표 변환", [3, 4],
            "학습 목표값에 " + transform + " 변환을 적용한다.", "metrics.json · target_transform", {"target_transform": transform})
    weighting = _mapping(_mapping(metrics.get("training_procedure")).get("temporal_sample_weighting"))
    if weighting.get("enabled") is True:
        add("time_weight", "최근 표본 가중 학습", [3],
            "시간에 따른 표본 가중치를 적용한다. 오래된 표본 " + str(weighting.get("w_min")) + "에서 최근 표본 " + str(weighting.get("w_max")) + "까지 사용한다.",
            "metrics.json · training_procedure.temporal_sample_weighting", weighting)
    if metrics.get("postprocess"):
        postprocess = str(metrics["postprocess"])
        add("postprocess", "역변환·음수 절삭" if postprocess == "expm1_then_clip_min_0" else postprocess,
            [4], "expm1로 원래 척도로 되돌린 뒤 음수 예측은 0으로 절삭한다." if postprocess == "expm1_then_clip_min_0" else "예측 후처리: " + postprocess,
            "metrics.json · postprocess", {"postprocess": postprocess})
    metric = metrics.get("metric") or structure.get("metric")
    if metric:
        add("metric", str(metric).upper() + " 평가", [4],
            "예측 결과를 " + str(metric).upper() + "로 평가한다. " + ("낮을수록 좋다." if (metrics.get("objective") or structure.get("objective")) == "minimize" else "목표 방향은 기록된 objective를 따른다."),
            "metrics.json · metric / pipeline_structure.json", {"metric": metric, "cv": metrics.get("cv_score", metrics.get("value"))}, "experiment")
    links = [("target", "features", "입력 표현"), ("target", "split", "검증 표본"),
             ("features", "hour_cycle", "시간 표현"), ("features", "month_cycle", "월 표현"),
             ("features", "impute", "결측 처리"), ("impute", "scale", "전처리 순서"),
             ("features", "estimator", "모델 입력"), ("hour_cycle", "estimator", "입력 피처"),
             ("month_cycle", "estimator", "입력 피처"), ("loss", "estimator", "학습 목적"),
             ("estimator", "ensemble", "추정기 결합"), ("time_weight", "estimator", "표본 가중치"),
             ("target_transform", "estimator", "학습 목표"), ("estimator", "postprocess", "예측 출력"),
             ("ensemble", "postprocess", "결합 예측"), ("target_transform", "postprocess", "목표 척도"),
             ("postprocess", "metric", "예측 평가"), ("split", "metric", "검증 조건")]
    identifiers = {node["id"] for node in nodes}
    return {"nodes": nodes, "edges": [{"source": a, "target": b, "label": label}
                                       for a, b, label in links if a in identifiers and b in identifiers]}


def _current_data_profile() -> dict:
    """Small CSV aggregates, computed without loading or fitting a model."""
    profile = _mapping(load_yaml(competition_dir(COMPETITION) / "execution_profile.yaml", {}))
    data = profile.get("data_dir")
    project = profile.get("project_root")
    if not data and not project:
        return {"message": "데이터 경로가 등록되지 않았습니다."}
    directory = Path(str(data)) if data else Path(str(project)) / "data"
    if not directory.is_absolute():
        if not project:
            return {"message": "상대 데이터 경로의 기준 폴더가 없습니다."}
        directory = Path(str(project)) / directory
    hourly = [[0.0, 0] for _ in range(24)]
    working = [[0.0, 0], [0.0, 0]]
    rows = 0
    excluded = 0
    try:
        with (directory / "train.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if rows + excluded >= 250_000:
                    return {"message": "미리보기 집계 범위(250,000행)를 초과했습니다."}
                try:
                    hour = datetime.fromisoformat(row["datetime"]).hour
                    count = float(row["count"])
                    day = int(row["workingday"])
                    if not math.isfinite(count) or count < 0 or day not in (0, 1):
                        raise ValueError("invalid observation")
                except (ValueError, KeyError, TypeError):
                    excluded += 1
                    continue
                hourly[hour][0] += count
                hourly[hour][1] += 1
                working[day][0] += count
                working[day][1] += 1
                rows += 1
    except (OSError, csv.Error, UnicodeError):
        return {"message": "현재 로컬 train.csv를 읽을 수 없습니다."}
    return {
        "rows": rows,
        "excluded": excluded,
        "hourly": [total / n if n else None for total, n in hourly],
        "workingday": [total / n if n else None for total, n in working],
        "source": "현재 로컬 train.csv · 실행 당시 입력과의 동일성은 확인되지 않음",
    }


def preview_payload(competition: str, requested_trial: str = "") -> dict:
    if competition != COMPETITION:
        raise FileNotFoundError("Bike Sharing 미리보기만 지원합니다.")
    if requested_trial and not re.fullmatch(r"trial_\d+", requested_trial):
        raise ValueError("잘못된 회차입니다.")
    state = _mapping(load_yaml(competition_dir(COMPETITION) / "state.yaml", {}))
    best = _mapping(_mapping(state.get("current_state")).get("best_trial"))
    trial = requested_trial or best.get("trial_id")
    if not isinstance(trial, str) or not re.fullmatch(r"trial_\d+", trial):
        raise FileNotFoundError("베스트 회차가 등록되지 않았습니다.")
    folder = trial_dir(COMPETITION, trial)
    structure = read_trial_json(folder, "pipeline_structure.json")
    if not _items(structure.get("stages")):
        raise FileNotFoundError("이 회차의 파이프라인 기록이 없습니다.")
    metrics = read_trial_json(folder, "metrics.json")
    delta = read_trial_json(folder, "pipeline_delta_applied.json")
    source = delta.get("source_trial_id") or metrics.get("base_trial")
    if source is not None and not re.fullmatch(r"trial_\d+", str(source)):
        source = None
    baseline = read_trial_json(trial_dir(COMPETITION, source), "metrics.json") if source else {}
    changed = {s.get("stage_id") for s in _items(delta.get("changes")) if isinstance(s, dict)} if source else set()
    training = _mapping(metrics.get("training_procedure"))
    if source and training and training != _mapping(baseline.get("training_procedure")):
        changed.add("training")
    groups = []
    stages = [dict(s, display_name=_stage_name(s.get("id", ""))) for s in _items(structure.get("stages")) if isinstance(s, dict) and s.get("included")]
    for stage in stages:
        for key in ("inputs", "outputs", "actual_applied", "code_locations"):
            stage[key] = _items(stage.get(key))
        stage["structured_details"] = _mapping(stage.get("structured_details"))
    for name, identifiers in GROUPS:
        selected = [s for s in stages if s.get("id") in identifiers]
        groups.append({"name": name, "stages": selected, "changed": any(s.get("id") in changed for s in selected)})
    return {
        "competition": COMPETITION,
        "trial": trial,
        "best_trial": best.get("trial_id"),
        "baseline": source,
        "metric": metrics.get("metric") or structure.get("metric"),
        "objective": metrics.get("objective") or structure.get("objective"),
        "cv": metrics.get("cv_score", metrics.get("value")),
        "base_cv": baseline.get("cv_score", baseline.get("value")),
        "lb": metrics.get("submitted_lb_score", metrics.get("lb_score", best.get("lb_score") if trial == best.get("trial_id") else None)),
        "groups": groups,
        "model_params": _mapping(metrics.get("model_params")),
        "training_procedure": training,
        "target_transform": metrics.get("target_transform"),
        "postprocess": metrics.get("postprocess"),
        "changed_stages": sorted(s for s in changed if isinstance(s, str)),
        "profile": _current_data_profile(),
        "knowledge": _applied_knowledge(structure, metrics, trial),
    }


def render_preview(competition: str, requested_trial: str = "") -> str:
    payload = preview_payload(competition, requested_trial)
    template = (Path(__file__).parent / "assets" / "desktop" / "bike_pipeline.html").read_text(encoding="utf-8")
    safe_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return attach_knowledge_graph(template.replace("__BIKE_PIPELINE_PAYLOAD__", safe_json))


def render_reference(competition: str, requested_trial: str = "") -> str:
    """Display the supplied reference itself, with its sandbox and CSP intact."""
    payload = preview_payload(competition, requested_trial)
    query = urlencode({"competition": competition, "trial": payload["trial"], "view": "records"})
    back = urlencode({"competition": competition, "preview_trial": payload["trial"]})
    source = (Path(__file__).parent / "assets" / "desktop" / "pipeline_constellation_reference.html").read_text(encoding="utf-8")
    # Preserve the pipeline document; only its knowledge controls open a new popup.
    source = source.replace("max-width:736px", "max-width:none", 1)
    toolbar = ('<div id="reference-toolbar" style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;'
               'padding:8px 12px;background:#10192c;color:#dce7f8;font:13px/1.6 sans-serif">'
               '<span>원본 시안 · trial_015 궤적 예시</span>'
               f'<a style="color:#b5d8ff" href="/_desktop/pipeline-preview?{escape(query, quote=True)}">Bike 실제 기록 보기</a>'
               f'<a style="color:#b5d8ff" href="/?{escape(back, quote=True)}">실험 상세로 돌아가기</a></div>')
    return attach_knowledge_graph(source.replace('<body>', '<body>' + toolbar, 1))


def decorate_bike_preview(soup) -> None:
    """Attach a local-only entry point inside the existing trial-detail dialog."""
    current = soup.select_one("#current-competition")
    detail = soup.select_one("#trial-detail-modal .modal-head")
    if not current or current.get("value") != COMPETITION or not detail:
        return
    link = soup.new_tag("a", href="/_desktop/pipeline-preview", attrs={"id": "bike-pipeline-preview-link", "class": "secondary"})
    link.string = "파이프라인 미리보기"
    detail.insert(1, link)
    script = soup.new_tag("script")
    script.string = r'''
document.querySelectorAll('[data-open-trial-detail]').forEach((button) => {
  button.addEventListener('click', () => {
    const link = document.getElementById('bike-pipeline-preview-link');
    const query = new URLSearchParams({competition: 'bike-sharing-demand', trial: button.dataset.openTrialDetail});
    link.href = '/_desktop/pipeline-preview?' + query;
  });
});
const previewTrial = new URLSearchParams(location.search).get('preview_trial');
if (previewTrial && /^trial_\d+$/.test(previewTrial)) {
  const trigger = [...document.querySelectorAll('[data-open-trial-detail]')]
    .find(button => button.dataset.openTrialDetail === previewTrial);
  if (trigger) trigger.click();
}
'''
    soup.body.append(script)
