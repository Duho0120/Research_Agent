"""Derive the graph's pipeline descriptions from a completed local run."""

import json
import math
import re

from .paths import experiment_dir

STAGES = {
    "data": ("데이터셋", "어떤 자료를 읽고 무엇을 맞힐지 정하는 단계입니다."),
    "prep": ("전처리·피처", "원본을 정리하고 모델에 어떤 정보를 보여줄지 결정하는 단계입니다."),
    "model": ("예측 모델", "입력 정보에서 규칙을 학습해 새 데이터의 값을 예측하는 단계입니다."),
    "train": ("학습·설정", "모델이 어떤 기준으로 틀린 정도를 계산하고 각 학습 예시를 얼마나 중요하게 볼지 정합니다."),
    "eval": ("평가", "학습에서 보지 않은 데이터로 모델이 얼마나 잘 맞히는지 확인하는 단계입니다."),
}
STRUCTURE_STAGES = {
    "data_load": "data", "dataset_dataloader": "data", "preprocessing": "prep",
    "feature_representation": "prep", "data_augmentation": "prep", "model_definition": "model",
    "training": "train", "loss_objective": "train", "data_split_cv": "eval", "evaluation": "eval",
}
SPLIT_NAMES = {
    "time_order_split": "과거 기록으로 학습하고 뒤쪽 기록으로 검증",
    "time_ordered_holdout": "과거 기록으로 학습하고 뒤쪽 기록으로 검증",
    "holdout_train_test_split": "데이터 일부를 따로 떼어 검증",
    "stratified_kfold": "정답 비율을 유지해 여러 구간으로 나눠 검증",
}


def _read(path):
    try:
        if path.resolve() == path:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, RuntimeError):
        pass
    return {}


def applied_stages(competition, trial_id):
    """The pipeline stages a SPECIFIC trial actually applied, from its own structural record -
    unlike pipeline_nodes(), which only looks at the single latest completed trial."""
    if not re.fullmatch(r"trial_\d+", trial_id or ""):
        return set()
    folder = experiment_dir(competition).parent.resolve() / competition / trial_id
    structure = _read(folder / "internal" / "pipeline_structure.json")
    if structure.get("competition") != competition or structure.get("trial_id") != trial_id:
        return set()
    return {STRUCTURE_STAGES[stage["id"]] for stage in structure.get("stages", [])
            if isinstance(stage, dict) and stage.get("included") and stage.get("id") in STRUCTURE_STAGES}


def _latest_run(competition):
    folder = experiment_dir(competition).parent.resolve() / competition
    trials = (path for path in folder.glob("trial_*") if re.fullmatch(r"trial_\d+", path.name))
    for trial in sorted(trials, key=lambda path: int(path.name[6:]), reverse=True):
        metrics = _read(trial / "metrics.json")
        if not metrics or metrics.get("competition", competition) != competition:
            continue
        if metrics.get("trial_id", metrics.get("trial", trial.name)) != trial.name:
            continue
        internal = trial / "internal"
        status = (_read(internal / "workspace_run.json") or _read(trial / "workspace_run.json")).get("status")
        if status and status != "completed":
            continue
        structure = _read(internal / "pipeline_structure.json")
        if structure.get("competition") != competition or structure.get("trial_id") != trial.name:
            continue
        stages = {stage["id"]: stage for stage in structure.get("stages", []) if isinstance(stage, dict)
                  and stage.get("included") and stage.get("id") in STRUCTURE_STAGES}
        if not stages:
            continue
        score = next((metrics[key] for key in ("cv_score", "value", "validation_accuracy", "accuracy")
                      if type(metrics.get(key)) in (int, float) and math.isfinite(metrics[key])), None)
        if score is None:
            continue
        return trial.name, structure, stages, metrics, score
    return "", {}, {}, {}, None


def _settings(stages, metrics, structure, score):
    details = {key: stage.get("structured_details") or {} for key, stage in stages.items()}
    data = details.get("data_load", {})
    model = details.get("model_definition", {})
    features = metrics.get("feature_columns") or details.get("feature_representation", {}).get("final_feature_columns")
    preprocessing = details.get("preprocessing", {})
    training = details.get("training", {})
    procedure = metrics.get("training_procedure") or {}
    weighting = procedure.get("temporal_sample_weighting") or {}
    weight_range = ""
    if weighting.get("enabled") and weighting.get("strategy") == "linear_ramp_by_time_index":
        low, high = weighting.get("w_min"), weighting.get("w_max")
        weight_range = "시간순으로 학습 가중치를 점진적으로 높임"
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            weight_range += f" ({low}배 → {high}배)"
    split = details.get("data_split_cv", {})
    method = metrics.get("validation_method") or split.get("method")
    fraction = metrics.get("validation_fraction", split.get("test_size"))
    try:
        ratio = float(fraction)
    except (TypeError, ValueError):
        ratio = 0
    if 0 < ratio < 1:
        fraction = f"{ratio:.0%}"
    metric = metrics.get("metric") or structure.get("metric")
    direction = {"minimize": "낮을수록 좋음", "maximize": "높을수록 좋음"}.get(
        metrics.get("objective") or details.get("loss_objective", {}).get("objective"))
    loss = details.get("loss_objective", {}).get("explicit_loss") or (model.get("parameters") or {}).get("loss")
    model_settings = [key + "=" + str(value).strip("'") for key, value in (model.get("parameters") or {}).items()]
    return {
        "data": [("사용 파일", data.get("required_files")), ("예측 대상", data.get("target_column")),
                 ("행 식별자", data.get("id_column"))],
        "prep": [("모델 입력", features), ("기록된 전처리", [step["operation"] for step in preprocessing.get("steps", [])
                                                         if isinstance(step, dict) and step.get("operation")])],
        "model": [("사용 모델", metrics.get("model_type") or model.get("estimator")),
                  ("구성 모델", [member.get("estimator") for member in model.get("members", [])
                               if isinstance(member, dict) and member.get("estimator")]),
                  ("주요 설정", model_settings)],
        "train": [("학습 손실", str(loss).strip("'") if loss else None),
                  ("목표값 변환", metrics.get("target_transform")), ("학습 가중치", weight_range),
                  ("학습 행 수", training.get("train_rows")), ("학습 모델 저장", training.get("checkpoint_path")),
                  ("학습 절차", next(iter(stages.get("training", {}).get("actual_applied") or []), "").replace("`", ""))],
        "eval": [("검증 방식", SPLIT_NAMES.get(method, method)), ("검증 비율", fraction),
                 ("평가 지표", [str(metric).upper(), direction] if metric and direction else metric),
                 ("로컬 검증 점수", f"{score:.5f}" if score is not None else None)],
    }


def pipeline_nodes(competition):
    trial, structure, stages, metrics, score = _latest_run(competition)
    settings = _settings(stages, metrics, structure, score)
    nodes = {}
    for key, (title, explanation) in STAGES.items():
        rows = [(label, ", ".join(map(str, value)) if isinstance(value, list) else value)
                for label, value in settings[key] if value not in (None, "", [])]
        applied, locations = [], []
        for stage_id, stage in stages.items():
            if STRUCTURE_STAGES[stage_id] == key:
                applied.extend(str(item).replace("`", "") for item in stage.get("actual_applied", []) if item)
                locations.extend(str(item) for item in stage.get("code_locations", []) if item)
        if applied and not rows:
            rows.append(("실행에서 확인한 내용", applied[0]))
        intro = explanation if rows else explanation + " 이 단계의 실제 설정을 보여줄 실행 기록이 아직 없습니다."
        if trial:
            rows.append(("참조 회차", f"{trial} · 가장 최근에 완료되어 검증 점수와 실행 구조를 확인할 수 있는 회차"))
        evidence = []
        if applied:
            evidence.append({"label": "실제 적용 기록", "text": "\n".join(applied)})
        if locations:
            evidence.append({"label": "관련 코드", "text": ", ".join(dict.fromkeys(locations))})
        nodes[key] = {
            "id": key, "type": "pipeline_stage", "trial_sources": [trial] if trial else [],
            "reading": {"title": title, "intro": intro, "rows": rows},
            "document": {"concepts": [{"name": title, "summary": explanation}],
                         "record_sections": evidence},
        }
    return nodes, bool(trial)
