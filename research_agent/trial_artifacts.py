from __future__ import annotations

import ast
import csv
import io
import json
import re
import shutil
import tokenize
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

from . import paths, simple_yaml
from .code_snapshot import load_trial_code_snapshot
from .execution_facts import resolve_trial_plan, write_executed_trial_facts
from .incremental_trial import write_effective_trial_artifacts
from .paths import competition_dir, trial_dir
from .store import read_text, write_text
from .trial_user_view import render_browse_paths as render_compact_browse_paths
from .trial_user_view import render_user_view_files, write_browse_index as write_compact_browse_index
from .user_summary_card import generate_low_cost_user_summary_card


DEBUG_FILE_NAMES = {
    "demo_plan_api_request.json",
    "demo_plan_api_response.json",
    "workspace_coding_api_request.json",
    "workspace_coding_api_response.json",
    "workspace_coding_agent_request.md",
}

INTERNAL_FILE_NAMES = {
    "demo_context.json",
    "demo_cycle_record.json",
    "demo_experiment_plan.json",
    "demo_one_cycle.json",
    "decision_card.json",
    "trial_memory_card.json",
    "metrics_collection.json",
    "workspace_coding_handoff.json",
    "workspace_coding_result.json",
    "workspace_coding_result_validation.json",
    "workspace_run.json",
    "execution_consistency.json",
}


def prepare_trial_execution_facts(competition: str, trial_id: str) -> dict[str, Any]:
    """Build code-derived pipeline facts before decision and memory records are written."""

    out_dir = trial_dir(competition, trial_id)
    summary = build_trial_summary(competition, trial_id)
    pipeline_structure = build_pipeline_structure(out_dir, summary)
    internal_dir = out_dir / "internal"
    write_text(
        internal_dir / "pipeline_structure.json",
        json.dumps(pipeline_structure, ensure_ascii=False, indent=2) + "\n",
    )
    write_effective_trial_artifacts(
        competition,
        trial_id,
        pipeline_structure=pipeline_structure,
    )
    return write_executed_trial_facts(
        competition,
        trial_id,
        pipeline_structure=pipeline_structure,
        summary=summary,
    )


def reconcile_trial_execution_metadata(competition: str, trial_id: str) -> dict[str, Any]:
    """Align decision-critical metrics metadata with executed code before final analysis."""

    out_dir = trial_dir(competition, trial_id)
    summary = build_trial_summary(competition, trial_id)
    structure = build_pipeline_structure(out_dir, summary)
    metrics = _read_json(out_dir / "metrics.json")
    plan = resolve_trial_plan(competition, trial_id)
    repairs: list[str] = []

    model_stage = next(
        (stage for stage in structure.get("stages", []) if stage.get("id") == "model_definition"),
        {},
    )
    model_details = (
        model_stage.get("structured_details")
        if isinstance(model_stage.get("structured_details"), dict)
        else {}
    )
    estimator = str(model_details.get("estimator") or "").strip()
    recorded_model = str(metrics.get("model") or metrics.get("model_type") or "").strip()
    if estimator and (not recorded_model or estimator.lower() not in recorded_model.lower()):
        metrics["model"] = estimator
        metrics["model_type"] = estimator
        metrics["model_details"] = model_details
        repairs.append(f"model_metadata:{recorded_model or 'missing'}->{estimator}")

    expected_trial = str(trial_id)
    if str(metrics.get("trial_id") or "") != expected_trial:
        metrics["trial_id"] = expected_trial
        metrics["trial"] = expected_trial
        repairs.append(f"trial_id_metadata->{expected_trial}")

    source_trial = plan.get("source_trial_id")
    if source_trial and metrics.get("source_trial_id") != source_trial:
        metrics["source_trial_id"] = source_trial
        metrics["base_trial"] = source_trial
        repairs.append(f"source_trial_id_metadata->{source_trial}")

    axis = plan.get("primary_change_axis")
    if axis and metrics.get("change_axis") != axis:
        metrics["change_axis"] = axis
        repairs.append(f"change_axis_metadata->{axis}")

    pipeline_summary = metrics.get("pipeline_summary")
    if not isinstance(pipeline_summary, dict):
        pipeline_summary = {}
    pipeline_summary.update(
        {
            "competition": competition,
            "trial": expected_trial,
            "trial_id": expected_trial,
            "base_trial": source_trial,
            "change_axis": axis,
        }
    )
    metrics["pipeline_summary"] = pipeline_summary

    if repairs:
        write_text(out_dir / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
        summary = build_trial_summary(competition, trial_id)
        structure = build_pipeline_structure(out_dir, summary)

    internal_dir = out_dir / "internal"
    write_text(
        internal_dir / "pipeline_structure.json",
        json.dumps(structure, ensure_ascii=False, indent=2) + "\n",
    )
    facts = write_executed_trial_facts(
        competition,
        trial_id,
        pipeline_structure=structure,
        summary=summary,
    )
    remaining = [
        issue
        for issue in structure.get("consistency_issues", [])
        if str(issue).startswith(("model_metadata_mismatch:", "trial_id_metadata_mismatch:"))
    ]
    result = {
        "competition": competition,
        "trial_id": trial_id,
        "status": "blocked" if remaining else ("corrected" if repairs else "ready"),
        "repairs": repairs,
        "remaining_issues": remaining,
        "all_consistency_issues": structure.get("consistency_issues", []),
        "executed_trial_facts": facts,
    }
    write_text(
        internal_dir / "execution_consistency.json",
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    return result


def trial_artifact_path(out_dir: Path, name: str) -> Path:
    root_path = out_dir / name
    if root_path.exists():
        return root_path
    return out_dir / "internal" / name


def trial_artifact_exists(out_dir: Path, name: str) -> bool:
    return trial_artifact_path(out_dir, name).exists()


def read_trial_json(out_dir: Path, name: str) -> dict[str, Any]:
    return _read_json(trial_artifact_path(out_dir, name))


def organize_trial_artifacts(
    competition: str,
    trial_id: str,
    *,
    low_cost_user_summary: bool = False,
    allow_api: bool = False,
    low_cost_summary_client: Any | None = None,
    plan_translation_client: Any | None = None,
) -> dict[str, Any]:
    """Write a compact human-facing README and tuck obvious debug artifacts away."""
    out_dir = trial_dir(competition, trial_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = build_trial_summary(competition, trial_id)
    pipeline_structure = build_pipeline_structure(out_dir, summary)
    moved_debug_files = _move_debug_files(out_dir)
    moved_internal_files = _move_internal_files(out_dir)
    summary["moved_debug_files"] = moved_debug_files
    summary["moved_internal_files"] = moved_internal_files
    summary["pipeline_structure_file"] = "internal/pipeline_structure.json"
    internal_dir = out_dir / "internal"
    write_text(
        internal_dir / "pipeline_structure.json",
        json.dumps(pipeline_structure, ensure_ascii=False, indent=2) + "\n",
    )
    summary.update(
        write_effective_trial_artifacts(
            competition,
            trial_id,
            pipeline_structure=pipeline_structure,
        )
    )
    facts = write_executed_trial_facts(
        competition,
        trial_id,
        pipeline_structure=pipeline_structure,
        summary=summary,
    )
    summary["executed_trial_facts_file"] = "internal/executed_trial_facts.json"
    summary["executed_trial_facts"] = facts
    low_cost_result: dict[str, Any] | None = None
    if low_cost_user_summary:
        low_cost_result = generate_low_cost_user_summary_card(
            competition,
            trial_id,
            out_dir,
            summary,
            allow_api=allow_api,
            client=low_cost_summary_client,
        )
        summary["low_cost_user_summary"] = low_cost_result
    summary["user_view_files"] = _write_user_view(
        out_dir, summary, allow_api=allow_api, plan_translation_client=plan_translation_client
    )
    if low_cost_result is not None:
        low_cost_path = out_dir / "internal" / "low_cost_user_summary_card.json"
        write_text(low_cost_path, json.dumps(low_cost_result, ensure_ascii=False, indent=2) + "\n")
        summary["low_cost_user_summary_files"] = ["internal/low_cost_user_summary_card.json"]
    summary["browse_view_files"] = _write_browse_view(competition, trial_id, out_dir, summary)

    write_text(out_dir / "README.md", render_trial_readme(summary))
    write_text(internal_dir / "artifact_manifest.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def build_trial_summary(competition: str, trial_id: str) -> dict[str, Any]:
    out_dir = trial_dir(competition, trial_id)
    metrics = _read_json(out_dir / "metrics.json")
    demo_cycle = read_trial_json(out_dir, "demo_one_cycle.json")
    after_coding = read_trial_json(out_dir, "workspace_after_coding_cycle.json")
    demo_record = read_trial_json(out_dir, "demo_cycle_record.json")
    workspace_result_cycle = read_trial_json(out_dir, "workspace_result_cycle.json")
    workspace_run = read_trial_json(out_dir, "workspace_run.json")
    code_result = read_trial_json(out_dir, "workspace_coding_result.json")
    metrics_collection = read_trial_json(out_dir, "metrics_collection.json")
    submit_manifest = _read_json(out_dir / "submit_manifest.json")
    submission_run = _read_json(out_dir / "submission_run.json")
    submission_result = _latest_submission_result(competition, trial_id)
    decision_card = read_trial_json(out_dir, "decision_card.json")
    profile = _load_execution_profile(competition)
    submission_paths = (
        profile.get("artifacts", {}).get("submission", [])
        if isinstance(profile.get("artifacts"), dict)
        else []
    )
    submission_file = (
        submit_manifest.get("submission_file")
        or submission_result.get("submission_file")
        or (submission_paths[0] if submission_paths else None)
    )

    status = _summary_status(
        workspace_result_cycle,
        demo_cycle,
        after_coding,
        demo_record,
        metrics_collection,
        workspace_run,
    )
    score = metrics.get("cv_score")
    metric = metrics.get("metric") or metrics_collection.get("metric")
    objective = metrics.get("objective") or metrics_collection.get("objective")
    changed_files = demo_record.get("changed_files") or code_result.get("changed_files") or []
    log_paths = demo_record.get("log_paths") or _workspace_log_paths(workspace_run)

    return {
        "competition": competition,
        "trial_id": trial_id,
        "status": status,
        "metric": metric,
        "objective": objective,
        "local_score": score,
        "metrics": metrics,
        "score_source": metrics_collection.get("score_source") or demo_record.get("score_source"),
        "plan_title": demo_record.get("plan_title") or _read_plan_title(out_dir),
        "changed_files": changed_files,
        "key_files": _key_files(out_dir),
        "log_paths": log_paths,
        "project_root": profile.get("project_root"),
        "python": profile.get("python"),
        "execution_commands": profile.get("commands") if isinstance(profile.get("commands"), dict) else {},
        "workspace_status": workspace_run.get("status"),
        "metrics_collection_status": metrics_collection.get("status"),
        "submit_manifest": submit_manifest,
        "submission_run": submission_run,
        "submission_result": submission_result,
        "submission_prepare_status": submit_manifest.get("status"),
        "submission_file": submission_file,
        "submitted_lb_score": submission_result.get("submitted_lb_score"),
        "submitted_rank": submission_result.get("submitted_rank"),
        "is_best_submission": submission_result.get("is_best"),
        "requires_user_approval": submit_manifest.get("requires_user_approval"),
        "decision_card": decision_card,
        "trial_decision": decision_card.get("decision"),
        "recommended_base_trial": decision_card.get("recommended_base_trial"),
        "rejected_axes": decision_card.get("rejected_axes", []),
    }


def _summary_status(
    workspace_result_cycle: dict[str, Any],
    demo_cycle: dict[str, Any],
    after_coding: dict[str, Any],
    demo_record: dict[str, Any],
    metrics_collection: dict[str, Any],
    workspace_run: dict[str, Any],
) -> str:
    result_status = workspace_result_cycle.get("status")
    if result_status == "already_processed":
        return "completed"
    if result_status:
        return str(result_status)
    if metrics_collection.get("status") == "collected" and workspace_run.get("status") == "completed":
        return "completed"
    return (
        demo_cycle.get("status")
        or after_coding.get("status")
        or demo_record.get("status")
        or metrics_collection.get("status")
        or "unknown"
    )


def _latest_submission_result(competition: str, trial_id: str) -> dict[str, Any]:
    log_path = paths.project_root() / "submissions" / competition / "submission_log.jsonl"
    if not log_path.is_file():
        return {}
    latest: dict[str, Any] = {}
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("trial_id") == trial_id:
            latest = row
    return latest


def _code_only_text(text: str) -> str:
    """`text` with comments and docstrings blanked out, everything else untouched.

    Every fact/stage check below decides "does this code do X" by searching
    for a keyword in the raw file text. A docstring or comment that merely
    *describes* X ("Augments the feature set with derived columns") reads
    identically to code that does it -- 236716 lost a full trial and a real
    DACON submission slot to exactly this, a docstring's "Augments" wording
    marking data_augmentation as already covered. Regular string literals
    (file paths, sklearn kwargs like strategy="median") are left alone --
    those are real code semantics several checks intentionally match
    against, so blanking every string would just trade one false-positive
    class for false negatives.

    Falls back to the original text on anything unparsable (non-Python
    files share this code path) rather than guessing.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", None) or []
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
            and first.value.end_lineno is not None
            and first.value.end_col_offset is not None
        ):
            expr = first.value
            spans.append(((expr.lineno, expr.col_offset), (expr.end_lineno, expr.end_col_offset)))
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                spans.append((tok.start, tok.end))
    except (tokenize.TokenizeError, IndentationError, SyntaxError, ValueError):
        pass
    if not spans:
        return text
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    chars = list(text)
    for (start_line, start_col), (end_line, end_col) in spans:
        start = line_starts[start_line - 1] + start_col
        end = line_starts[end_line - 1] + end_col
        for i in range(start, min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def build_pipeline_structure(out_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    code_files = _project_code_files(summary)
    code_text = "\n".join(_code_only_text(text) for _, text in code_files)
    stage_context = _stage_context(summary, code_files, code_text)
    stages = [
        _stage(
            "imports_setup",
            "Imports & Setup",
            True,
            "모든 실행 파이프라인은 라이브러리 import와 경로/config 초기화가 필요합니다.",
            stage_context,
            role="실험 실행에 필요한 라이브러리, 경로, 설정값을 준비합니다.",
            inputs=["workspace_config.json", "Execution Profile", "Python runtime"],
            outputs=["reproducible runtime context"],
            checks=["필요 패키지가 import 되는지", "입출력 경로가 workspace 내부인지"],
        ),
        _stage(
            "data_load",
            "Data Load",
            True,
            "대회 데이터 또는 사용자 제공 데이터를 읽어야 하므로 항상 포함합니다.",
            stage_context,
            role="원본 train/test 데이터를 읽고 이후 단계에 전달합니다.",
            inputs=["data/train.csv", "data/test.csv", "workspace data directory"],
            outputs=["raw train/test dataframe or dataset objects"],
            checks=["파일 존재 여부", "shape", "column list", "target/id column 확인"],
        ),
        _stage(
            "preprocessing",
            "Preprocessing",
            True,
            "결측치, 범주형/수치형 변환, 스케일링 등 최소 전처리 전략을 명시해야 합니다.",
            stage_context,
            role="원본 데이터를 모델 입력 가능한 형태로 정리합니다.",
            inputs=["raw features"],
            outputs=["clean model-ready features"],
            checks=["결측치 처리 방식", "categorical/numeric feature 분리", "train/test transform 일관성"],
        ),
        _stage(
            "data_split_cv",
            "Data Split / CV Strategy",
            True,
            "검증 점수의 의미를 판단하려면 split 또는 CV 전략이 독립적으로 보여야 합니다.",
            stage_context,
            role="학습/검증 분리 또는 CV 전략을 정의합니다.",
            inputs=["training data", "target"],
            outputs=["train/validation split or fold assignments"],
            checks=["stratify/group/time split 필요 여부", "random seed", "metric과 split의 적합성"],
        ),
        _stage(
            "feature_representation",
            "Feature / Representation Construction",
            _contains_any(code_text, ["feature", "token", "embedding", "representation", "derive", "engineer"]),
            "원본 feature를 그대로 쓰지 않고 파생변수, 토큰, 임베딩 등 표현을 만들 때 포함합니다.",
            stage_context,
            role="모델이 더 잘 학습할 수 있도록 입력 표현을 구성합니다.",
            inputs=["preprocessed features"],
            outputs=["derived features or representations"],
            checks=["새 feature의 의미", "leakage 가능성", "train/test 동일 적용"],
            conditional=True,
        ),
        _stage(
            "data_augmentation",
            "Data Augmentation",
            _contains_any(code_text, ["augment", "augmentation", "transform(", "randomcrop", "flip", "colorjitter"]),
            "이미지, 시퀀스, 딥러닝 학습처럼 무작위 변형이 필요한 경우에만 포함합니다.",
            stage_context,
            role="학습 데이터에 변형을 적용해 일반화를 돕습니다.",
            inputs=["training samples"],
            outputs=["augmented training samples"],
            checks=["검증/테스트에는 augmentation 미적용", "label 보존 여부", "seed/reproducibility"],
            conditional=True,
        ),
        _stage(
            "dataset_dataloader",
            "Dataset / DataLoader",
            _has_dataset_loader_usage(code_files),
            "배치 기반 프레임워크를 사용할 때 포함합니다. tabular sklearn baseline에서는 보통 제외됩니다.",
            stage_context,
            role="배치 단위 학습을 위한 데이터 접근 골격을 제공합니다.",
            inputs=["preprocessed samples"],
            outputs=["batch iterator"],
            checks=["Dataset 내부에 전처리/증강 로직을 숨기지 않았는지", "batch shape", "shuffle 설정"],
            conditional=True,
        ),
        _stage(
            "model_definition",
            "Model Definition",
            True,
            "모든 실험은 어떤 모델을 학습하는지 명확히 정의해야 합니다.",
            stage_context,
            role="모델 구조 또는 모델 family를 정의합니다.",
            inputs=["model-ready features"],
            outputs=["untrained model or estimator"],
            checks=["모델 family", "주요 hyperparameter", "pretrained/fine-tuning 여부"],
        ),
        _stage(
            "loss_objective",
            "Loss Function / Objective",
            True,
            "딥러닝 loss 또는 sklearn 내부 objective와 대회 metric의 관계를 분리해 기록합니다.",
            stage_context,
            role="학습 최적화 목표와 평가 metric의 관계를 명시합니다.",
            inputs=["model predictions", "target"],
            outputs=["optimization objective"],
            checks=["loss와 metric이 어긋나지 않는지", "class imbalance 처리 필요 여부"],
        ),
        _stage(
            "training",
            "Training",
            True,
            "실험 파이프라인은 모델 학습 단계를 반드시 포함합니다.",
            stage_context,
            role="모델을 학습하고 재현 가능한 학습 결과를 생성합니다.",
            inputs=["train split", "model", "objective"],
            outputs=["trained model"],
            checks=["seed", "fit 호출", "학습 시간", "학습 실패 로그"],
        ),
        _stage(
            "training_curve",
            "Training Curve",
            _contains_any(code_text, ["epoch", "history", "loss_curve", "train_loss", "val_loss"]),
            "epoch 기반 반복 학습일 때 강력히 권장됩니다. 단순 sklearn baseline에서는 보통 제외됩니다.",
            stage_context,
            role="학습 과정의 수렴/과적합 여부를 확인합니다.",
            inputs=["per-epoch training logs"],
            outputs=["curve data or plot"],
            checks=["train/validation divergence", "early stopping 근거"],
            conditional=True,
        ),
        _stage(
            "evaluation",
            "Evaluation",
            True,
            "로컬 검증 점수 없이는 다음 개선 방향을 판단할 수 없습니다.",
            stage_context,
            role="대회 metric 또는 로컬 proxy metric을 계산합니다.",
            inputs=["validation predictions", "validation target"],
            outputs=["metrics.json", "cv_score"],
            checks=["metric key", "objective direction", "score reproducibility"],
        ),
        _stage(
            "model_checkpoint",
            "Model Save / Checkpoint",
            _contains_any(code_text, ["joblib", "pickle", "torch.save", "save_model", ".save("]),
            "다음 trial 재사용, 롤백, 제출 재현이 필요하면 포함합니다.",
            stage_context,
            role="학습된 모델 또는 checkpoint를 저장합니다.",
            inputs=["trained model"],
            outputs=["model artifact"],
            checks=["저장 위치가 outputs/ 또는 허용된 artifact 경로인지", "재로드 가능성"],
            conditional=True,
        ),
        _stage(
            "test_inference_output",
            "Test Inference / Output",
            True,
            "대회 제출 또는 결과 검토를 위해 test 추론과 output 생성 단계가 필요합니다.",
            stage_context,
            role="test set 예측과 제출/출력 파일을 생성합니다.",
            inputs=["test data", "trained model"],
            outputs=["submission.csv or prediction artifact"],
            checks=["id column 보존", "submission format", "row count"],
        ),
    ]
    return {
        "schema_version": "1.0",
        "competition": summary["competition"],
        "trial_id": summary["trial_id"],
        "source": "rule_based_trial_artifact_analysis",
        "metric": summary.get("metric"),
        "objective": summary.get("objective"),
        "project_root": summary.get("project_root"),
        "notes": [
            "실행 코드는 .py 파일을 기준으로 유지합니다.",
            "이 구조 명세는 노트북처럼 위에서 아래로 읽히도록 생성된 사용자/에이전트 공용 컨텍스트입니다.",
            "다음 trial에서는 stages[].included, code_locations, improvement_handles를 참고해 수정 축을 정합니다.",
        ],
        "consistency_issues": _pipeline_consistency_issues(summary, stages),
        "stages": stages,
    }


def _stage_context(summary: dict[str, Any], code_files: list[tuple[str, str]], code_text: str) -> dict[str, Any]:
    return {
        "summary": summary,
        "code_files": code_files,
        "code_text": code_text,
    }


def _stage(
    stage_id: str,
    name: str,
    included: bool,
    reason: str,
    context: dict[str, Any],
    *,
    role: str,
    inputs: list[str],
    outputs: list[str],
    checks: list[str],
    conditional: bool = False,
) -> dict[str, Any]:
    return {
        "id": stage_id,
        "name": name,
        "included": bool(included),
        "required": not conditional,
        "reason": reason if included else f"이번 trial에서는 제외 또는 미탐지: {reason}",
        "role": role,
        "code_locations": _code_locations_for_stage(stage_id, context["code_files"]),
        "inputs": inputs,
        "outputs": outputs,
        "checks": checks,
        "improvement_handles": _improvement_handles(stage_id),
    }


def _project_code_files(summary: dict[str, Any]) -> list[tuple[str, str]]:
    snapshot = _code_files_from_saved_snapshot(summary)
    if snapshot:
        return snapshot
    snapshot = _code_files_from_coding_result(summary)
    if snapshot:
        return snapshot
    project = summary.get("project_root")
    if not project:
        return []
    root = Path(str(project))
    if not root.is_dir():
        return []
    result: list[tuple[str, str]] = []
    candidates = [str(item) for item in summary.get("changed_files", [])]
    for extra in ["workspace_config.json", "src/baseline.py", "train_step.py", "predict_step.py", "test_step.py"]:
        if extra not in candidates:
            candidates.append(extra)
    for item in candidates:
        relative = _safe_relative_file(item)
        if relative is None:
            continue
        path = root / Path(*relative.parts)
        if not path.is_file() or not _is_text_code_file(path):
            continue
        result.append((relative.as_posix(), read_text(path, default="")))
    return result


def _code_files_from_saved_snapshot(summary: dict[str, Any]) -> list[tuple[str, str]]:
    competition = summary.get("competition")
    trial_id = summary.get("trial_id")
    if not competition or not trial_id:
        return []
    out_dir = trial_dir(str(competition), str(trial_id))
    # Structural verification needs complete syntax, not a prompt-sized preview.
    return load_trial_code_snapshot(out_dir)


def _workspace_pipeline_summary(summary: dict[str, Any]) -> dict[str, Any]:
    project = summary.get("project_root")
    if not project:
        return {}
    data = _read_json(Path(str(project)) / "outputs" / "pipeline_summary.json")
    return data if isinstance(data, dict) else {}


def _pipeline_submission_columns(pipeline_summary: dict[str, Any]) -> list[str] | None:
    # Actual writers nest this under "submission": {"columns": [...]}; a
    # top-level "submission_columns" key is also accepted for callers that
    # pre-flatten the summary. Without this, the nested shape silently missed
    # and downstream code fell back to a single generic "target" column name
    # even when the real submission schema had multiple prediction columns.
    columns = pipeline_summary.get("submission_columns")
    if not isinstance(columns, list):
        submission = pipeline_summary.get("submission")
        if isinstance(submission, dict):
            columns = submission.get("columns")
    return columns if isinstance(columns, list) and columns else None


def _submission_csv_header(summary: dict[str, Any]) -> list[str] | None:
    """The real column names, read off the artifact that was actually written.

    pipeline_summary.json is a sidecar the legacy execution model's own
    scoring harness happened to write; the contract model never produces it,
    so every contract-model trial fell straight through to a hardcoded
    "target" column that does not exist in that competition (e.g. 236716's
    real columns are id,x,y,z). outputs/submission.csv is not a sidecar --
    it is the deliverable -- so it exists under both execution models
    whenever a trial actually completed.
    """
    project = summary.get("project_root")
    if not project:
        return None
    path = Path(str(project)) / "outputs" / "submission.csv"
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), None)
    except (OSError, csv.Error):
        return None
    return header if header else None


def _effective_submission_columns(
    summary: dict[str, Any], pipeline_summary: dict[str, Any]
) -> list[str] | None:
    """pipeline_summary.json first (it may carry columns in a deliberate
    order or with names the CSV header abbreviates), the real CSV header
    otherwise -- never a guess."""
    return _pipeline_submission_columns(pipeline_summary) or _submission_csv_header(summary)


def _code_files_from_coding_result(summary: dict[str, Any]) -> list[tuple[str, str]]:
    competition = summary.get("competition")
    trial_id = summary.get("trial_id")
    if not competition or not trial_id:
        return []
    out_dir = trial_dir(str(competition), str(trial_id))
    result = read_trial_json(out_dir, "workspace_coding_result.json")
    file_updates = result.get("file_updates")
    if not isinstance(file_updates, list):
        return []
    files: list[tuple[str, str]] = []
    for update in file_updates:
        if not isinstance(update, dict):
            continue
        relative = _safe_relative_file(update.get("path"))
        content = update.get("content")
        if relative is None or not isinstance(content, str):
            continue
        files.append((relative.as_posix(), content))
    return files


def _code_locations_for_stage(stage_id: str, code_files: list[tuple[str, str]]) -> list[str]:
    keywords = {
        "imports_setup": ["import ", "from "],
        "data_load": ["read_csv", "read_parquet", "load_data", "data_dir"],
        "preprocessing": ["preprocess", "imputer", "onehot", "scaler", "columntransformer", "pipeline("],
        "data_split_cv": ["train_test_split", "stratified", "kfold", "cross_val", "fold"],
        "feature_representation": ["feature", "token", "embedding", "representation", "derive"],
        "data_augmentation": ["augment", "transform(", "randomcrop", "flip", "colorjitter"],
        "dataset_dataloader": ["dataset", "dataloader", "__getitem__", "torch.utils.data", "tf.data"],
        "model_definition": ["model", "classifier", "regressor", "logisticregression", "randomforest", "xgb", "lgbm"],
        "loss_objective": ["loss", "criterion", "objective", "metric", "accuracy", "roc_auc", "rmse"],
        "training": [".fit(", "fit(", "train", "trainer"],
        "training_curve": ["epoch", "history", "loss_curve", "train_loss", "val_loss"],
        "evaluation": ["accuracy_score", "roc_auc", "f1_score", "mean_squared_error", "cv_score", "metrics"],
        "model_checkpoint": ["joblib", "pickle", "torch.save", "save_model", ".save("],
        "test_inference_output": ["predict", "submission", "to_csv", "id_column"],
    }
    needles = keywords.get(stage_id, [])
    locations: list[str] = []
    for relative, text in code_files:
        lowered = _code_only_text(text).lower()
        if any(needle.lower() in lowered for needle in needles):
            locations.append(relative)
    if not locations:
        fallback = {
            "imports_setup": ["train_step.py", "predict_step.py", "test_step.py"],
            "data_load": ["src/", "train_step.py"],
            "preprocessing": ["src/"],
            "data_split_cv": ["train_step.py"],
            "model_definition": ["src/", "train_step.py"],
            "loss_objective": ["train_step.py"],
            "training": ["train_step.py"],
            "evaluation": ["train_step.py"],
            "test_inference_output": ["predict_step.py"],
        }.get(stage_id, [])
        locations.extend(item for item in fallback if _changed_file_matches(code_files, item))
    return _unique(locations)


def _changed_file_matches(code_files: list[tuple[str, str]], candidate: str) -> bool:
    if candidate.endswith("/"):
        return any(relative.startswith(candidate) for relative, _ in code_files)
    return any(relative == candidate for relative, _ in code_files)


def _improvement_handles(stage_id: str) -> list[str]:
    mapping = {
        "data_load": ["data quality", "schema validation"],
        "preprocessing": ["missing value policy", "categorical encoding", "scaling", "leakage prevention"],
        "data_split_cv": ["validation strategy", "CV configuration", "seed stability"],
        "feature_representation": ["feature engineering", "representation learning"],
        "data_augmentation": ["augmentation policy", "generalization"],
        "dataset_dataloader": ["batching", "sampling", "data pipeline speed"],
        "model_definition": ["model family", "architecture", "pretraining"],
        "loss_objective": ["loss/metric alignment", "class imbalance"],
        "training": ["hyperparameters", "optimizer", "runtime"],
        "training_curve": ["overfitting diagnosis", "early stopping"],
        "evaluation": ["metric reliability", "error analysis"],
        "model_checkpoint": ["rollback", "reproducibility"],
        "test_inference_output": ["submission format", "post-processing"],
    }
    return mapping.get(stage_id, [])


def _contains_any(text: str, needles: list[str]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _is_text_code_file(path: Path) -> bool:
    return path.suffix.lower() in {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
        ".ini",
    }


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _stage_context(summary: dict[str, Any], code_files: list[tuple[str, str]], code_text: str) -> dict[str, Any]:
    return {
        "summary": summary,
        "code_files": code_files,
        "code_text": code_text,
        "code_constants": _extract_code_constants(code_files),
        "pipeline_facts": _extract_pipeline_facts(summary, code_files, code_text),
        "pipeline_details": _extract_pipeline_details(summary, code_files, code_text),
    }


def _stage(
    stage_id: str,
    name: str,
    included: bool,
    reason: str,
    context: dict[str, Any],
    *,
    role: str,
    inputs: list[str],
    outputs: list[str],
    checks: list[str],
    conditional: bool = False,
) -> dict[str, Any]:
    descriptions = _stage_descriptions()
    described = descriptions.get(stage_id, {})
    actual = context.get("pipeline_facts", {}).get(stage_id, [])
    if not actual and included and stage_id == "feature_representation":
        details = context.get("pipeline_details", {}).get(stage_id, {})
        final_features = details.get("final_feature_columns", []) if isinstance(details, dict) else []
        if final_features:
            actual = [f"최종 모델 입력 피처는 {', '.join(str(item) for item in final_features)}입니다."]
    if not actual and not included:
        actual = ["이번 실험에서는 해당 단계를 적용하지 않았습니다."]
    details = context.get("pipeline_details", {}).get(stage_id, {})
    return {
        "id": stage_id,
        "name": name,
        "included": bool(included),
        "required": not conditional,
        "reason": described.get("reason", reason) if included else described.get("excluded_reason", f"이번 trial에서는 제외되었습니다: {reason}"),
        "role": described.get("role", role),
        "code_locations": _code_locations_for_stage(stage_id, context["code_files"]),
        "inputs": described.get("inputs", inputs),
        "outputs": described.get("outputs", outputs),
        "checks": described.get("checks", checks),
        "actual_applied": actual,
        "structured_details": details,
        "improvement_handles": _improvement_handles(stage_id),
    }


def _contains_any(text: str, needles: list[str]) -> bool:
    filtered = [needle for needle in needles if needle != "transform("]
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in filtered)


def _extract_code_constants(code_files: list[tuple[str, str]]) -> dict[str, list[Any]]:
    constants: dict[str, list[Any]] = {}
    for _, text in code_files:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        assignments = [node for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign))]
        unresolved: list[tuple[str, ast.AST]] = []
        for node in assignments:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_node = node.value
            if value_node is None:
                continue
            for target in targets:
                if not isinstance(target, ast.Name) or not target.id.isupper():
                    continue
                try:
                    value = ast.literal_eval(value_node)
                except (ValueError, TypeError):
                    unresolved.append((target.id, value_node))
                    continue
                if isinstance(value, list):
                    constants[target.id] = value
        for _ in range(len(unresolved) + 1):
            progressed = False
            remaining: list[tuple[str, ast.AST]] = []
            for name, value_node in unresolved:
                value = _resolve_list_expression(value_node, constants)
                if value is None:
                    remaining.append((name, value_node))
                    continue
                constants[name] = value
                progressed = True
            unresolved = remaining
            if not progressed:
                break
    return constants


def _resolve_list_expression(node: ast.AST, constants: dict[str, list[Any]]) -> list[Any] | None:
    if isinstance(node, ast.Name):
        value = constants.get(node.id)
        return list(value) if isinstance(value, list) else None
    if isinstance(node, (ast.List, ast.Tuple)):
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError):
            return None
        return list(value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_list_expression(node.left, constants)
        right = _resolve_list_expression(node.right, constants)
        if left is not None and right is not None:
            return [*left, *right]
    return None


def _has_dataset_loader_usage(code_files: list[tuple[str, str]]) -> bool:
    for relative, text in code_files:
        if not relative.lower().endswith(".py"):
            continue
        tree = _parse_ast(text)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = _call_name(node)
                if name in {"Dataset", "DataLoader", "__getitem__"}:
                    return True
                if name.startswith("torch.utils.data") or name.startswith("tf.data"):
                    return True
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                module = str(getattr(node, "module", "") or "")
                imported = {alias.name for alias in node.names}
                if module.startswith(("torch.utils.data", "tensorflow.data")):
                    return True
                if imported & {"Dataset", "DataLoader"}:
                    return True
    return False


def _extract_pipeline_facts_legacy(
    summary: dict[str, Any],
    code_files: list[tuple[str, str]],
    code_text: str,
) -> dict[str, list[str]]:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    pipeline_summary = _workspace_pipeline_summary(summary)
    constants = _extract_code_constants(code_files)
    lowered = code_text.lower()
    facts: dict[str, list[str]] = {stage: [] for stage in _stage_descriptions()}

    imported = []
    for name, needle in [
        ("pandas", "import pandas"),
        ("numpy", "import numpy"),
        ("sklearn", "sklearn"),
        ("joblib", "joblib"),
        ("pathlib.Path", "from pathlib import path"),
    ]:
        if needle in lowered:
            imported.append(name)
    if imported:
        facts["imports_setup"].append(f"사용 라이브러리/도구: {', '.join(imported)}.")
    setup_paths = []
    for name in ["CONFIG_PATH", "OUTPUT_DIR", "MODEL_PATH", "METRICS_PATH", "SUBMISSION_PATH"]:
        if name.lower() in lowered:
            setup_paths.append(name)
    if setup_paths:
        facts["imports_setup"].append(f"workspace 기준 경로 상수 {', '.join(setup_paths)}를 정의합니다.")

    required_files = _workspace_config_required_files(code_files)
    if "read_csv" in lowered:
        files = ", ".join(required_files) if required_files else "train/test CSV"
        facts["data_load"].append(f"`pd.read_csv`로 {files}를 읽습니다.")
    target = (
        pipeline_summary.get("target_column")
        or _workspace_config_value(code_files, "target_column")
        or "target"
    )
    identifier = (
        pipeline_summary.get("id_column")
        or _workspace_config_value(code_files, "id_column")
        or "id"
    )
    facts["data_load"].append(f"학습 타깃은 `{target}`, 제출 ID는 `{identifier}`로 사용합니다.")

    numeric = _feature_list(metrics, constants, "numeric")
    categorical = _feature_list(metrics, constants, "categorical")
    features = [str(item) for item in metrics.get("features") or constants.get("FEATURE_COLUMNS", [])]
    if numeric:
        facts["preprocessing"].append(f"수치형 피처는 {', '.join(numeric)}입니다.")
    if categorical:
        facts["preprocessing"].append(f"범주형 피처는 {', '.join(categorical)}입니다.")
    if 'simpleimputer(strategy="median")' in lowered or "simpleimputer(strategy='median')" in lowered:
        facts["preprocessing"].append("수치형 결측치는 `SimpleImputer(strategy=\"median\")`으로 대체합니다.")
    if 'simpleimputer(strategy="most_frequent")' in lowered or "simpleimputer(strategy='most_frequent')" in lowered:
        facts["preprocessing"].append("범주형 결측치는 `SimpleImputer(strategy=\"most_frequent\")`으로 대체합니다.")
    if "standardscaler" in lowered:
        facts["preprocessing"].append("수치형 피처에는 `StandardScaler`를 적용합니다.")
    if "onehotencoder" in lowered:
        encoder_note = "`OneHotEncoder`를 적용합니다."
        if "handle_unknown=\"ignore\"" in code_text or "handle_unknown='ignore'" in code_text:
            encoder_note = "`OneHotEncoder(handle_unknown=\"ignore\")`를 적용합니다."
        facts["preprocessing"].append(f"범주형 피처에는 {encoder_note}")
    preprocessing_meta = metrics.get("preprocessing") if isinstance(metrics.get("preprocessing"), dict) else {}
    if preprocessing_meta.get("numeric_imputation") and not any("수치형 결측치" in item for item in facts["preprocessing"]):
        facts["preprocessing"].append(f"수치형 결측치는 `{preprocessing_meta['numeric_imputation']}` 방식으로 대체합니다.")
    if preprocessing_meta.get("categorical_imputation") and not any("범주형 결측치" in item for item in facts["preprocessing"]):
        facts["preprocessing"].append(f"범주형 결측치는 `{preprocessing_meta['categorical_imputation']}` 방식으로 대체합니다.")
    if preprocessing_meta.get("numeric_scaling") and not any("StandardScaler" in item for item in facts["preprocessing"]):
        facts["preprocessing"].append(f"수치형 피처에는 `{preprocessing_meta['numeric_scaling']}`를 적용합니다.")
    if preprocessing_meta.get("categorical_encoding") and not any("OneHotEncoder" in item for item in facts["preprocessing"]):
        facts["preprocessing"].append(f"범주형 피처에는 `{preprocessing_meta['categorical_encoding']}`를 적용합니다.")

    validation_method = metrics.get("validation_method")
    if validation_method:
        facts["data_split_cv"].append(f"`metrics.json` 기준 검증 방식은 `{validation_method}`입니다.")
    split_strategy = metrics.get("split_strategy")
    if split_strategy:
        facts["data_split_cv"].append(f"`metrics.json` 기준 split 전략은 `{split_strategy}`입니다.")
    if "stratifiedkfold" in lowered:
        facts["data_split_cv"].append("클래스 비율을 유지하는 `StratifiedKFold`를 사용합니다.")
    if "n_splits" in lowered and "stratifiedkfold" in lowered:
        facts["data_split_cv"].append("fold 수는 데이터의 최소 클래스 수를 고려하되 최대 5-fold로 제한합니다.")
    if "shuffle=true" in lowered:
        facts["data_split_cv"].append("fold 생성 시 `shuffle=True`를 사용합니다.")
    random_state = metrics.get("random_state")
    if random_state is not None:
        facts["data_split_cv"].append(f"재현성을 위해 `random_state={random_state}`를 기록합니다.")
    if "train_test_split" in lowered:
        split_note = "데이터가 CV에 충분하지 않을 때 `train_test_split` fallback을 사용합니다."
        if "test_size=0.2" in lowered:
            split_note += " 이때 `test_size=0.2`를 사용합니다."
        facts["data_split_cv"].append(split_note)

    derived: list[str] = []
    if "familysize" in lowered:
        derived.append("`FamilySize = SibSp + Parch + 1`")
    if "isalone" in lowered:
        derived.append("`IsAlone = FamilySize == 1`")
    if "title" in lowered and "_extract_title" in lowered:
        derived.append("`Name`에서 `Title`을 추출하고 희귀 호칭을 그룹화")
    if derived:
        facts["feature_representation"].append("파생 피처: " + "; ".join(derived) + ".")
    if features:
        facts["feature_representation"].append(f"최종 모델 입력 피처는 {', '.join(features)}입니다.")

    if _contains_any(code_text, ["augment", "augmentation", "randomcrop", "horizontalflip", "colorjitter", "mixup", "cutmix"]):
        facts["data_augmentation"].append("코드에서 데이터 증강 로직을 사용합니다.")
    else:
        facts["data_augmentation"].append("이번 tabular baseline에서는 데이터 증강을 적용하지 않았습니다.")

    model_type = metrics.get("model_type")
    if model_type:
        facts["model_definition"].append(f"모델 family는 `{model_type}`입니다.")
    if "logisticregression" in lowered:
        params = []
        if "max_iter=1000" in lowered:
            params.append("max_iter=1000")
        if "solver=\"lbfgs\"" in code_text or "solver='lbfgs'" in code_text:
            params.append("solver=\"lbfgs\"")
        if random_state is not None:
            params.append(f"random_state={random_state}")
        suffix = f" ({', '.join(params)})" if params else ""
        facts["model_definition"].append(f"`LogisticRegression`{suffix}을 사용합니다.")

    metric = metrics.get("metric") or summary.get("metric")
    objective = metrics.get("objective") or summary.get("objective")
    if metric:
        facts["loss_objective"].append(f"평가 지표는 `{metric}`이며 목표 방향은 `{objective}`입니다.")
    if "logisticregression" in lowered:
        facts["loss_objective"].append("명시적 loss 함수를 따로 구현하지 않고 sklearn `LogisticRegression`의 내부 최적화 목적을 사용합니다.")

    if ".fit(" in lowered or "fit(" in lowered:
        facts["training"].append("검증 점수를 계산한 뒤 전체 학습 데이터로 최종 pipeline을 다시 fit합니다.")
    if "joblib.dump" in lowered or "pickle.dump" in lowered:
        facts["training"].append("학습된 pipeline과 메타데이터를 model bundle로 저장합니다.")

    score = metrics.get("cv_score")
    if score is not None:
        facts["evaluation"].append(f"`cv_score`는 {score}입니다.")
    fold_scores = metrics.get("fold_scores")
    if isinstance(fold_scores, list) and fold_scores:
        facts["evaluation"].append(f"fold별 점수 {len(fold_scores)}개를 `fold_scores`에 저장했습니다.")
    if "validation_accuracy" in metrics:
        facts["evaluation"].append("`validation_accuracy`와 `cv_score`를 동일한 로컬 검증 점수로 기록합니다.")

    if "joblib.dump" in lowered:
        facts["model_checkpoint"].append("`outputs/model.joblib`에 학습된 모델 bundle을 저장합니다.")
    else:
        facts["model_checkpoint"].append("이번 실험에서는 별도 모델 checkpoint 저장을 확인하지 못했습니다.")

    if "submission.csv" in lowered:
        facts["test_inference_output"].append("`outputs/submission.csv`를 생성합니다.")
    submission_columns = _effective_submission_columns(summary, pipeline_summary)
    if isinstance(submission_columns, list) and submission_columns:
        facts["test_inference_output"].append(
            "제출 파일은 " + ", ".join(f"`{column}`" for column in submission_columns) + " 컬럼을 사용합니다."
        )
    elif identifier and target:
        facts["test_inference_output"].append(f"제출 파일은 `{identifier}`, `{target}` 두 컬럼을 사용합니다.")
    predict_text = _predict_body_text(code_files)
    if "astype(int)" in predict_text or "np.where" in predict_text:
        facts["test_inference_output"].append("예측값은 제출 전에 정수형/binary 값으로 정리합니다.")

    return {key: _unique([item for item in value if item]) for key, value in facts.items()}


def _workspace_config_value(code_files: list[tuple[str, str]], key: str) -> str | None:
    for relative, text in code_files:
        if PurePosixPath(relative).name != "workspace_config.json":
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return None
        item = value.get(key)
        return str(item) if item is not None else None
    return None


def _workspace_config_required_files(code_files: list[tuple[str, str]]) -> list[str]:
    for relative, text in code_files:
        if PurePosixPath(relative).name != "workspace_config.json":
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return []
        files = value.get("required_data_files")
        return [str(item) for item in files] if isinstance(files, list) else []
    return []


def _extract_pipeline_facts(
    summary: dict[str, Any],
    code_files: list[tuple[str, str]],
    code_text: str,
) -> dict[str, list[str]]:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    pipeline_summary = _workspace_pipeline_summary(summary)
    constants = _extract_code_constants(code_files)
    lowered = code_text.lower()
    facts: dict[str, list[str]] = {stage: [] for stage in _stage_descriptions()}

    imported: list[str] = []
    for name, needle in [
        ("pandas", "import pandas"),
        ("numpy", "import numpy"),
        ("sklearn", "sklearn"),
        ("joblib", "import joblib"),
        ("pathlib.Path", "from pathlib import path"),
    ]:
        if needle in lowered:
            imported.append(name)
    if imported:
        facts["imports_setup"].append(f"사용 라이브러리/도구: {', '.join(imported)}.")

    setup_paths = [name for name in ["CONFIG_PATH", "DATA_DIR", "OUTPUT_DIR", "MODEL_PATH", "METRICS_PATH", "SUBMISSION_PATH"] if name.lower() in lowered]
    if setup_paths:
        facts["imports_setup"].append(f"workspace 기준 경로 상수 {', '.join(setup_paths)}를 정의합니다.")

    required_files = _workspace_config_required_files(code_files)
    if "read_csv" in lowered:
        files = ", ".join(required_files) if required_files else "train/test CSV"
        facts["data_load"].append(f"`pd.read_csv`로 {files}를 읽습니다.")
    explicit_target = (
        pipeline_summary.get("target_column")
        or _workspace_config_value(code_files, "target_column")
        or _constant_string_value(code_files, "TARGET_COLUMN")
    )
    identifier = (
        pipeline_summary.get("id_column")
        or _workspace_config_value(code_files, "id_column")
        or _constant_string_value(code_files, "ID_COLUMN")
        or "id"
    )
    submission_columns_for_target = _effective_submission_columns(summary, pipeline_summary)
    if explicit_target:
        target = explicit_target
    elif isinstance(submission_columns_for_target, list) and len(submission_columns_for_target) >= 2:
        # No single target column exists (e.g. multi-column regression like
        # id,x,y,z); reporting a fabricated "target" column name here was the
        # source of a real planning bug -- a later trial's plan claimed the
        # submission had an "id,target" schema that never existed, because
        # this fact line always asserted a literal "target" column even when
        # none was ever detected.
        target = ",".join(str(column) for column in submission_columns_for_target[1:])
    else:
        target = "target"
    facts["data_load"].append(f"학습 타깃은 `{target}`, 제출 ID는 `{identifier}`로 사용합니다.")

    numeric = _feature_list(metrics, constants, "numeric")
    categorical = _feature_list(metrics, constants, "categorical")
    features = _final_feature_list(metrics, constants)
    if numeric:
        facts["preprocessing"].append(f"수치형 피처는 {', '.join(numeric)}입니다.")
    if categorical:
        facts["preprocessing"].append(f"범주형 피처는 {', '.join(categorical)}입니다.")
    if 'simpleimputer(strategy="median")' in lowered or "simpleimputer(strategy='median')" in lowered:
        facts["preprocessing"].append("수치형 결측치는 `SimpleImputer(strategy=\"median\")`으로 대체합니다.")
    if 'simpleimputer(strategy="most_frequent")' in lowered or "simpleimputer(strategy='most_frequent')" in lowered:
        facts["preprocessing"].append("범주형 결측치는 `SimpleImputer(strategy=\"most_frequent\")`으로 대체합니다.")
    if "standardscaler" in lowered:
        facts["preprocessing"].append("수치형 피처에는 `StandardScaler`를 적용합니다.")
    if "onehotencoder" in lowered:
        encoder_note = "`OneHotEncoder`를 적용합니다."
        if "handle_unknown=\"ignore\"" in code_text or "handle_unknown='ignore'" in code_text:
            encoder_note = "`OneHotEncoder(handle_unknown=\"ignore\")`를 적용합니다."
        facts["preprocessing"].append(f"범주형 피처에는 {encoder_note}")
    preprocessing_meta = metrics.get("preprocessing") if isinstance(metrics.get("preprocessing"), dict) else {}
    if not any("결측치" in item or "imputation" in item.lower() for item in facts["preprocessing"]):
        if preprocessing_meta.get("numeric"):
            facts["preprocessing"].append(f"수치형 피처 처리: {preprocessing_meta['numeric']}.")
        if preprocessing_meta.get("categorical"):
            facts["preprocessing"].append(f"범주형 피처 처리: {preprocessing_meta['categorical']}.")
    if preprocessing_meta.get("fit_scope"):
        facts["preprocessing"].append(str(preprocessing_meta["fit_scope"]))

    validation_method = metrics.get("validation_method")
    if validation_method:
        facts["data_split_cv"].append(f"`metrics.json` 기준 검증 방식은 `{validation_method}`입니다.")
    if "stratifiedkfold" in lowered:
        facts["data_split_cv"].append("클래스 비율을 유지하는 `StratifiedKFold`를 사용합니다.")
    if "n_splits" in lowered and "stratifiedkfold" in lowered:
        facts["data_split_cv"].append("fold 수는 데이터의 최소 클래스 수를 고려해 정합니다.")
    if "shuffle=true" in lowered:
        facts["data_split_cv"].append("fold 생성 시 `shuffle=True`를 사용합니다.")
    random_state = metrics.get("random_state")
    if random_state is not None:
        facts["data_split_cv"].append(f"재현성을 위해 `random_state={random_state}`를 기록합니다.")
    if "train_test_split" in lowered:
        split_note = "`train_test_split`으로 학습/검증 holdout split을 구성합니다."
        if "test_size=0.2" in lowered:
            split_note += " 이때 `test_size=0.2`를 사용합니다."
        if "stratify=" in lowered:
            split_note += " 가능한 경우 target 분포를 유지하도록 `stratify`를 사용합니다."
        facts["data_split_cv"].append(split_note)
    validation_details = _validation_details(metrics, code_text, lowered)
    if validation_details.get("method") == "time_ordered_holdout":
        split_note = "시간 순서를 유지한 holdout 검증을 사용합니다."
        if validation_details.get("train_fraction") is not None:
            split_note += f" 앞 {float(validation_details['train_fraction']):.0%}를 학습에 사용합니다."
        if validation_details.get("sorted_by"):
            split_note += f" `{validation_details['sorted_by']}` 기준으로 정렬합니다."
        facts["data_split_cv"].append(split_note)

    derived: list[str] = []
    if "familysize" in lowered:
        derived.append("`FamilySize = SibSp + Parch + 1`")
    if "family_size" in lowered:
        derived.append("`family_size = SibSp + Parch + 1`")
    if "isalone" in lowered:
        derived.append("`IsAlone = FamilySize == 1`")
    if "is_alone" in lowered:
        derived.append("`is_alone = family_size == 1`")
    if "title" in lowered and ("extract_title" in lowered or "_extract_title" in lowered):
        derived.append("`Name`에서 `Title`을 추출하고 희귀 호칭을 그룹화")
    datetime_features = [item for item in features if item.casefold().startswith(("dt_", "date_", "time_"))]
    if datetime_features:
        derived.append(f"`{identifier}`에서 시간 파생 피처 생성: {', '.join(datetime_features)}")
    if derived:
        facts["feature_representation"].append("파생 피처: " + "; ".join(_unique(derived)) + ".")
    if features:
        facts["feature_representation"].append(f"최종 모델 입력 피처는 {', '.join(features)}입니다.")

    if _contains_any(code_text, ["augment", "augmentation", "randomcrop", "horizontalflip", "colorjitter", "mixup", "cutmix"]):
        facts["data_augmentation"].append("코드에서 데이터 증강 로직을 사용합니다.")
    else:
        facts["data_augmentation"].append("이번 tabular baseline에서는 데이터 증강을 적용하지 않았습니다.")

    model_type = metrics.get("model_type") or metrics.get("model")
    if model_type:
        facts["model_definition"].append(f"모델 family는 `{model_type}`입니다.")
    if "logisticregression" in lowered:
        params = _estimator_params(code_text, "LogisticRegression")
        suffix = f" ({', '.join(params)})" if params else ""
        facts["model_definition"].append(f"`LogisticRegression`{suffix}을 사용합니다.")
    if "randomforestclassifier" in lowered:
        params = _estimator_params(code_text, "RandomForestClassifier")
        if not params:
            params = [f"{key}={metrics[key]}" for key in ["n_estimators", "max_depth", "min_samples_leaf", "random_state"] if key in metrics]
        suffix = f" ({', '.join(params)})" if params else ""
        facts["model_definition"].append(f"`RandomForestClassifier`{suffix}를 사용합니다.")
    model_details = _model_details(metrics, code_text, lowered)
    estimator = str(model_details.get("estimator") or "")
    if estimator and not any(estimator in item for item in facts["model_definition"]):
        parameters = model_details.get("parameters") if isinstance(model_details.get("parameters"), dict) else {}
        rendered_params = ", ".join(f"{key}={value}" for key, value in parameters.items())
        suffix = f" ({rendered_params})" if rendered_params else ""
        facts["model_definition"].append(f"`{estimator}`{suffix}를 사용합니다.")

    metric = metrics.get("metric") or summary.get("metric")
    objective = metrics.get("objective") or summary.get("objective")
    if metric:
        facts["loss_objective"].append(f"평가 지표는 `{metric}`이며 목표 방향은 `{objective}`입니다.")
    if "logisticregression" in lowered:
        facts["loss_objective"].append("명시적 loss 함수를 따로 구현하지 않고 sklearn `LogisticRegression`의 내부 최적화 목적을 사용합니다.")
    if "randomforestclassifier" in lowered:
        facts["loss_objective"].append("명시적 loss 함수를 따로 구현하지 않고 sklearn `RandomForestClassifier`의 분류 기준을 사용합니다.")
    if estimator and not any(estimator in item for item in facts["loss_objective"]):
        facts["loss_objective"].append(f"명시적 loss 구현 대신 `{estimator}`의 내부 학습 목적을 사용합니다.")

    if ".fit(" in lowered or "fit(" in lowered:
        facts["training"].append("검증 점수를 계산한 뒤 학습 pipeline을 fit합니다.")
    checkpoint_writer = _checkpoint_writer(lowered)
    if checkpoint_writer:
        facts["training"].append("학습된 pipeline과 메타데이터를 model bundle로 저장합니다.")

    score = metrics.get("cv_score")
    if score is not None:
        facts["evaluation"].append(f"`cv_score`는 {score}입니다.")
    fold_scores = metrics.get("fold_scores")
    if isinstance(fold_scores, list) and fold_scores:
        facts["evaluation"].append(f"fold별 점수 {len(fold_scores)}개를 `fold_scores`에 저장했습니다.")
    if "validation_accuracy" in metrics:
        facts["evaluation"].append("`validation_accuracy`와 `cv_score`를 동일한 로컬 검증 점수로 기록합니다.")

    if checkpoint_writer:
        model_path = _checkpoint_path(code_files, lowered)
        if model_path:
            facts["model_checkpoint"].append(f"`{model_path}`에 학습된 모델 bundle을 저장합니다.")
        else:
            facts["model_checkpoint"].append(f"학습된 모델 bundle을 `{checkpoint_writer}`로 저장합니다.")
    else:
        facts["model_checkpoint"].append("이번 실험에서는 별도 모델 checkpoint 저장을 확인하지 못했습니다.")

    if "submission.csv" in lowered:
        facts["test_inference_output"].append("`outputs/submission.csv`를 생성합니다.")
    submission_columns = _effective_submission_columns(summary, pipeline_summary)
    if isinstance(submission_columns, list) and submission_columns:
        facts["test_inference_output"].append(
            "제출 파일은 " + ", ".join(f"`{column}`" for column in submission_columns) + " 컬럼을 사용합니다."
        )
    elif identifier and target:
        facts["test_inference_output"].append(f"제출 파일은 `{identifier}`, `{target}` 두 컬럼을 사용합니다.")
    predict_text = _predict_body_text(code_files)
    if "astype(int)" in predict_text or "np.where" in predict_text:
        facts["test_inference_output"].append("예측값은 제출 전에 정수형/binary 값으로 정리합니다.")

    return {key: _unique([item for item in value if item]) for key, value in facts.items()}


def _extract_pipeline_details(
    summary: dict[str, Any],
    code_files: list[tuple[str, str]],
    code_text: str,
) -> dict[str, dict[str, Any]]:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    pipeline_summary = _workspace_pipeline_summary(summary)
    constants = _extract_code_constants(code_files)
    lowered = code_text.lower()
    explicit_target = (
        pipeline_summary.get("target_column")
        or _workspace_config_value(code_files, "target_column")
        or _constant_string_value(code_files, "TARGET_COLUMN")
    )
    identifier = (
        pipeline_summary.get("id_column")
        or _workspace_config_value(code_files, "id_column")
        or _constant_string_value(code_files, "ID_COLUMN")
        or "id"
    )
    submission_columns = _effective_submission_columns(summary, pipeline_summary)
    if explicit_target:
        target = explicit_target
    elif isinstance(submission_columns, list) and len(submission_columns) >= 2:
        target = ",".join(str(column) for column in submission_columns[1:])
    else:
        target = "target"
    prediction_column = target
    required_files = _workspace_config_required_files(code_files)
    numeric = _feature_list(metrics, constants, "numeric")
    categorical = _feature_list(metrics, constants, "categorical")
    final_features = _final_feature_list(metrics, constants)
    derived_features = _derived_feature_details(lowered, final_features, identifier=identifier)
    raw_feature_columns = _raw_feature_columns(numeric, categorical, derived_features)
    preprocessing_steps = _preprocessing_step_details(metrics, code_text, lowered, numeric, categorical)
    validation = _validation_details(metrics, code_text, lowered)
    model = _model_details(metrics, code_text, lowered)
    checkpoint = _checkpoint_path(code_files, lowered)

    details: dict[str, dict[str, Any]] = {
        "data_load": {
            "required_files": required_files,
            "target_column": target,
            "id_column": identifier,
            "loader": "pandas.read_csv" if "read_csv" in lowered else "unknown",
        },
        "preprocessing": {
            "raw_feature_columns": raw_feature_columns,
            "numeric_features": numeric,
            "categorical_features": categorical,
            "steps": preprocessing_steps,
        },
        "data_split_cv": validation,
        "feature_representation": {
            "derived_features": derived_features,
            "final_feature_columns": final_features,
        },
        "model_definition": model,
        "loss_objective": {
            "metric": metrics.get("metric") or summary.get("metric"),
            "objective": metrics.get("objective") or summary.get("objective"),
            "explicit_loss": None,
            "library_objective": model.get("estimator") if model else None,
        },
        "training": {
            "fit_detected": ".fit(" in lowered or "fit(" in lowered,
            "checkpoint_path": checkpoint,
            "train_rows": metrics.get("train_rows"),
            "validation_rows": metrics.get("validation_rows"),
        },
        "evaluation": {
            "score_source": summary.get("score_source"),
            "cv_score": metrics.get("cv_score"),
            "validation_accuracy": metrics.get("validation_accuracy"),
            "fold_scores": metrics.get("fold_scores"),
        },
        "model_checkpoint": {
            "checkpoint_path": checkpoint,
            "writer": _checkpoint_writer(lowered),
        },
        "test_inference_output": {
            "submission_path": "outputs/submission.csv" if "submission.csv" in lowered else None,
            "id_column": identifier,
            "prediction_column": prediction_column,
            "postprocessing": _prediction_postprocessing(code_files),
        },
    }
    return {key: value for key, value in details.items() if _has_detail(value)}


def _derived_feature_details(
    lowered: str,
    final_features: list[str],
    *,
    identifier: str = "datetime",
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    final_lookup = {item.lower(): item for item in final_features}
    family_name = final_lookup.get("family_size") or final_lookup.get("familysize")
    if (family_name or "family_size" in lowered or "familysize" in lowered) and "sibsp" in lowered and "parch" in lowered:
        family_name = family_name or ("family_size" if "family_size" in lowered else "FamilySize")
        details.append(
            {
                "name": family_name,
                "source_columns": ["SibSp", "Parch"],
                "formula": "SibSp + Parch + 1",
                "purpose": "동승 가족 규모를 생존 예측 신호로 사용",
            }
        )
    elif family_name:
        details.append(
            {
                "name": family_name,
                "source_columns": [],
                "formula": "declared in final feature list; source formula was not found in executable code",
                "purpose": "코드에서 파생 공식을 확인해야 하는 선언형 피처",
            }
        )
    alone_name = final_lookup.get("is_alone") or final_lookup.get("isalone")
    if alone_name or "is_alone" in lowered or "isalone" in lowered:
        alone_name = alone_name or ("is_alone" if "is_alone" in lowered else "IsAlone")
        family_ref = family_name or ("family_size" if "family_size" in lowered else "FamilySize")
        details.append(
            {
                "name": alone_name,
                "source_columns": [family_ref],
                "formula": f"{family_ref} == 1",
                "purpose": "혼자 탑승했는지 여부를 binary feature로 표현",
            }
        )
    if final_lookup.get("title") or ("title" in lowered and ("extract_title" in lowered or "_extract_title" in lowered or "str.extract" in lowered)):
        details.append(
            {
                "name": final_lookup.get("title") or "Title",
                "source_columns": ["Name"],
                "formula": "Name에서 쉼표와 마침표 사이의 호칭을 추출하고 일부 호칭을 정규화",
                "purpose": "성별/사회적 호칭 정보를 범주형 피처로 사용",
            }
        )
    if (final_lookup.get("deck") or "deck" in lowered) and "cabin" in lowered:
        details.append(
            {
                "name": final_lookup.get("deck") or "Deck",
                "source_columns": ["Cabin"],
                "formula": "Cabin first letter, missing/blank values -> U",
                "purpose": "객실 구역 정보를 범주형 피처로 사용",
            }
        )
    if (final_lookup.get("fareperperson") or "fareperperson" in lowered) and "fare" in lowered:
        details.append(
            {
                "name": final_lookup.get("fareperperson") or "FarePerPerson",
                "source_columns": ["Fare", family_name or "FamilySize"],
                "formula": "Fare / FamilySize",
                "purpose": "가족 규모를 고려한 1인당 운임 피처",
            }
        )
    for name in final_features:
        normalized = name.casefold()
        if not normalized.startswith(("dt_", "date_", "time_")):
            continue
        component = normalized.split("_", 1)[-1]
        details.append(
            {
                "name": name,
                "source_columns": [identifier],
                "formula": f"datetime.{component}",
                "purpose": "시간 패턴을 모델 입력으로 표현",
            }
        )
    return details


def _feature_list(metrics: dict[str, Any], constants: dict[str, list[Any]], kind: str) -> list[str]:
    if kind == "numeric":
        metric_keys = ["numeric_features", "numeric_feature_columns"]
        constant_keys = ["NUMERIC_FEATURES", "NUMERIC_FEATURE_CANDIDATES", "NUMERIC_COLUMNS"]
    else:
        metric_keys = ["categorical_features", "categorical_feature_columns"]
        constant_keys = ["CATEGORICAL_FEATURES", "CATEGORICAL_FEATURE_CANDIDATES", "CATEGORICAL_COLUMNS"]
    for key in metric_keys:
        value = metrics.get(key)
        if isinstance(value, list):
            return [str(item) for item in value]
    feature_summary = metrics.get("feature_summary") if isinstance(metrics.get("feature_summary"), dict) else {}
    summary_value = feature_summary.get(f"{kind}_features")
    if isinstance(summary_value, list):
        return [str(item) for item in summary_value]
    for key in constant_keys:
        value = constants.get(key)
        if isinstance(value, list):
            return [str(item) for item in value]
    return []


def _final_feature_list(metrics: dict[str, Any], constants: dict[str, list[Any]]) -> list[str]:
    value = metrics.get("features") or metrics.get("feature_columns")
    if isinstance(value, list):
        return [str(item) for item in value]
    feature_summary = metrics.get("feature_summary") if isinstance(metrics.get("feature_summary"), dict) else {}
    numeric = feature_summary.get("numeric_features") if isinstance(feature_summary.get("numeric_features"), list) else []
    categorical = (
        feature_summary.get("categorical_features")
        if isinstance(feature_summary.get("categorical_features"), list)
        else []
    )
    combined = [str(item) for item in [*numeric, *categorical]]
    if combined:
        return combined
    constant_features = constants.get("FEATURE_COLUMNS") or constants.get("FEATURES")
    if isinstance(constant_features, list):
        return [str(item) for item in constant_features]
    numeric_constants = constants.get("NUMERIC_FEATURES") or []
    categorical_constants = constants.get("CATEGORICAL_FEATURES") or []
    if isinstance(numeric_constants, list) or isinstance(categorical_constants, list):
        return [str(item) for item in [*numeric_constants, *categorical_constants]]
    return []


def _raw_feature_columns(
    numeric: list[str],
    categorical: list[str],
    derived_features: list[dict[str, Any]],
) -> list[str]:
    derived_names = {str(item.get("name")) for item in derived_features if item.get("name")}
    columns: list[str] = []
    for column in [*numeric, *categorical]:
        if column not in derived_names:
            columns.append(column)
    for feature in derived_features:
        for source in feature.get("source_columns", []):
            if source not in derived_names:
                columns.append(str(source))
    return _unique(columns)


def _preprocessing_step_details(
    metrics: dict[str, Any],
    code_text: str,
    lowered: str,
    numeric: list[str],
    categorical: list[str],
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    preprocessing_meta = metrics.get("preprocessing") if isinstance(metrics.get("preprocessing"), dict) else {}
    numeric_imputation = _imputation_strategy(
        preprocessing_meta.get("numeric_imputation") or preprocessing_meta.get("numeric"),
        default="median",
    )
    categorical_imputation = _imputation_strategy(
        preprocessing_meta.get("categorical_imputation") or preprocessing_meta.get("categorical"),
        default="most_frequent",
    )
    numeric_scaling = preprocessing_meta.get("numeric_scaling")
    categorical_encoding = preprocessing_meta.get("categorical_encoding")
    if (
        'simpleimputer(strategy="median")' in lowered
        or "simpleimputer(strategy='median')" in lowered
        or numeric_imputation
    ):
        steps.append(
            {
                "applies_to": "numeric_features",
                "columns": numeric,
                "operation": "SimpleImputer",
                "parameters": {"strategy": str(numeric_imputation or "median")},
            }
        )
    if (
        'simpleimputer(strategy="most_frequent")' in lowered
        or "simpleimputer(strategy='most_frequent')" in lowered
        or categorical_imputation
    ):
        steps.append(
            {
                "applies_to": "categorical_features",
                "columns": categorical,
                "operation": "SimpleImputer",
                "parameters": {"strategy": str(categorical_imputation or "most_frequent")},
            }
        )
    scaler_names = {"RobustScaler", "StandardScaler", "MinMaxScaler", "MaxAbsScaler",
                    "PowerTransformer", "QuantileTransformer", "Normalizer"}
    scaler_calls: list[tuple[str, dict[str, Any]]] = []
    try:
        for node in ast.walk(ast.parse(code_text)):
            if isinstance(node, ast.Call) and _call_name(node.func) in scaler_names:
                scaler_calls.append((_call_name(node.func), {
                    kw.arg: _safe_unparse(kw.value) for kw in node.keywords if kw.arg
                }))
    except SyntaxError:
        pass
    if not scaler_calls and numeric_scaling:
        scaler_calls = [(str(numeric_scaling), {})]
    for scaler_operation, parameters in scaler_calls:
        steps.append(
            {
                "applies_to": "numeric_features",
                "columns": numeric,
                "operation": scaler_operation,
                "parameters": parameters,
            }
        )
    if "onehotencoder" in lowered or categorical_encoding:
        params: dict[str, Any] = {}
        if "handle_unknown=\"ignore\"" in code_text or "handle_unknown='ignore'" in code_text:
            params["handle_unknown"] = "ignore"
        if categorical_encoding and "handle_unknown_ignore" in str(categorical_encoding):
            params.setdefault("handle_unknown", "ignore")
        steps.append(
            {
                "applies_to": "categorical_features",
                "columns": categorical,
                "operation": "OneHotEncoder" if "onehotencoder" in lowered else str(categorical_encoding),
                "parameters": params,
            }
        )
    return steps


def _imputation_strategy(value: Any, *, default: str) -> str | None:
    if value is None:
        return None
    text = str(value).lower().replace("-", "_")
    if "most_frequent" in text or "most frequent" in text:
        return "most_frequent"
    if "median" in text:
        return "median"
    if "mean" in text:
        return "mean"
    if "constant" in text:
        return "constant"
    return str(value) or default


def _validation_details(metrics: dict[str, Any], code_text: str, lowered: str) -> dict[str, Any]:
    details: dict[str, Any] = {}
    split_strategy = metrics.get("split_strategy")
    if metrics.get("validation_method"):
        details["method"] = metrics.get("validation_method")
    elif "stratifiedkfold" in lowered:
        details["method"] = "stratified_k_fold_cv"
    elif "train_test_split" in lowered:
        details["method"] = "holdout_train_test_split"
    elif "sort_values" in lowered and re.search(r"\.iloc\s*\[\s*:?\s*split_", lowered):
        details["method"] = "time_ordered_holdout"
        details["split_strategy"] = "time_ordered"
    if split_strategy:
        details["split_strategy"] = split_strategy
    n_splits = re.search(r"n_splits\s*=\s*([^,\n\)]+)", code_text)
    if n_splits:
        details["n_splits"] = n_splits.group(1).strip()
    test_size = re.search(r"test_size\s*=\s*([^,\n\)]+)", code_text)
    if metrics.get("validation_size") is not None:
        details["test_size"] = metrics["validation_size"]
    elif test_size:
        details["test_size"] = test_size.group(1).strip()
    elif re.search(r"(?m)split_\w*\s*=\s*[^\n]*\b0\.8\b", lowered):
        details["train_fraction"] = 0.8
        details["test_size"] = 0.2
    sort_match = re.search(r"sort_values\(\s*([^,\)]+)", code_text)
    if sort_match and details.get("method") == "time_ordered_holdout":
        details["sorted_by"] = sort_match.group(1).strip()
    random_state = metrics.get("random_state")
    if random_state is None:
        random_state = metrics.get("random_seed")
    if random_state is not None:
        details["random_state"] = random_state
    elif "random_state" in lowered:
        random_state_match = re.search(r"random_state\s*=\s*([^,\n\)]+)", code_text)
        if random_state_match:
            details["random_state"] = random_state_match.group(1).strip()
    details["stratify"] = "stratify=" in lowered or "stratifiedkfold" in lowered
    if split_strategy and "stratified" in str(split_strategy).lower():
        details["stratify"] = True
    return details


def _model_details(metrics: dict[str, Any], code_text: str, lowered: str) -> dict[str, Any]:
    candidates = [
        "VotingClassifier",
        "StackingClassifier",
        "VotingRegressor",
        "StackingRegressor",
        "XGBRegressor",
        "LGBMRegressor",
        "CatBoostRegressor",
        "HistGradientBoostingRegressor",
        "GradientBoostingRegressor",
        "RandomForestRegressor",
        "ExtraTreesRegressor",
        "XGBClassifier",
        "LGBMClassifier",
        "CatBoostClassifier",
        "HistGradientBoostingClassifier",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "ExtraTreesClassifier",
        "LogisticRegression",
        "LinearRegression",
        "ElasticNet",
        "Lasso",
        "Ridge",
        "SVR",
        "SVC",
        "KNeighborsRegressor",
        "KNeighborsClassifier",
        "SGDRegressor",
        "SGDClassifier",
        "DummyRegressor",
        "DummyClassifier",
    ]
    estimator = ""
    for candidate in candidates:
        if f"{candidate.lower()}(" in lowered:
            estimator = candidate
            break
    if not estimator:
        estimator = str(metrics.get("model") or metrics.get("model_type") or "")
    if not estimator:
        return {}
    call_details = _estimator_call_details(code_text, estimator)
    params = call_details.get("parameters") or _params_list_to_dict(_estimator_params(code_text, estimator))
    if estimator == "RandomForestClassifier":
        for key in ["n_estimators", "max_depth", "min_samples_leaf", "random_state"]:
            if key in metrics and key not in params:
                params[key] = metrics[key]
    result = {
        "estimator": estimator,
        "parameters": params,
        "pretrained": False,
        "pipeline_container": "sklearn.pipeline.Pipeline" if "pipeline(" in lowered else None,
    }
    if call_details.get("members"):
        result["members"] = call_details["members"]
    return result


def _pipeline_consistency_issues(summary: dict[str, Any], stages: list[dict[str, Any]]) -> list[str]:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    recorded_model = str(metrics.get("model") or metrics.get("model_type") or "").strip()
    model_stage = next((stage for stage in stages if stage.get("id") == "model_definition"), {})
    details = model_stage.get("structured_details") if isinstance(model_stage.get("structured_details"), dict) else {}
    code_model = str(details.get("estimator") or "").strip()
    issues: list[str] = []
    if recorded_model and code_model and code_model.lower() not in recorded_model.lower():
        issues.append(f"model_metadata_mismatch:metrics={recorded_model};code={code_model}")
    recorded_trial = str(metrics.get("trial_id") or "").strip()
    expected_trial = str(summary.get("trial_id") or "").strip()
    if recorded_trial and expected_trial and recorded_trial != expected_trial:
        issues.append(f"trial_id_metadata_mismatch:metrics={recorded_trial};expected={expected_trial}")
    return issues


def _estimator_call_details(code_text: str, estimator_name: str) -> dict[str, Any]:
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) != estimator_name:
            continue
        constants = _scalar_constants_from_text(code_text)
        parameters = {
            keyword.arg: _safe_unparse(keyword.value)
            for keyword in node.keywords
            if keyword.arg and keyword.arg != "estimators"
        }
        parameters = {key: constants.get(value, value) for key, value in parameters.items()}
        members: list[dict[str, Any]] = []
        for child in ast.walk(node):
            if child is node or not isinstance(child, ast.Call):
                continue
            name = _call_name(child.func)
            if not name or name == estimator_name:
                continue
            if not (name.endswith("Classifier") or name.endswith("Regressor") or name == "LogisticRegression"):
                continue
            members.append(
                {
                    "estimator": name,
                    "parameters": {
                        keyword.arg: _safe_unparse(keyword.value)
                        for keyword in child.keywords
                        if keyword.arg
                    },
                }
            )
            members[-1]["parameters"] = {
                key: constants.get(value, value)
                for key, value in members[-1]["parameters"].items()
            }
        return {"parameters": parameters, "members": members}
    return {}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expression>"


def _params_list_to_dict(items: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        params[key] = value.strip().strip("\"'")
    return params


def _predict_body_text(code_files: list[tuple[str, str]]) -> str:
    """Source of predict()/postprocess() only, lower-cased.

    np.where and astype(int) are general-purpose calls that show up for
    reasons unrelated to prediction post-processing -- 236716's model.py uses
    np.where(dt == 0, 1e-6, dt) purely to guard a division, nowhere near
    where predictions are produced. Searching the whole file for these
    tokens reads that guard as evidence the model binarizes its output.
    Scoping to the functions that actually shape what gets submitted is the
    same fix _per_sample_load_issues already applies to load_samples for the
    same reason: a token search needs a function boundary to mean anything.
    """
    texts: list[str] = []
    for _relative, text in code_files:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                "predict",
                "postprocess",
            }:
                segment = ast.get_source_segment(text, node)
                if segment:
                    texts.append(_code_only_text(segment))
    return "\n".join(texts).lower()


def _prediction_postprocessing(code_files: list[tuple[str, str]]) -> list[str]:
    predict_text = _predict_body_text(code_files)
    steps: list[str] = []
    if "astype(int)" in predict_text:
        steps.append("astype(int)")
    if "np.where" in predict_text:
        steps.append("np.where")
    return steps


def _checkpoint_writer(lowered: str) -> str | None:
    if "joblib.dump" in lowered:
        return "joblib.dump"
    if "from joblib import" in lowered and re.search(r"\bdump\s*\(", lowered):
        return "joblib.dump"
    if "pickle.dump" in lowered:
        return "pickle.dump"
    return None


def _checkpoint_path(code_files: list[tuple[str, str]], lowered: str) -> str | None:
    configured = _path_constant_value(code_files, "MODEL_PATH")
    if configured:
        return configured
    match = re.search(r"""["']([^"']+\.(?:joblib|pkl|pickle|pt|pth|keras))["']""", lowered)
    if not match:
        return None
    name = match.group(1).replace("\\", "/")
    if "/" in name:
        return name
    return f"outputs/{name}"


def _has_detail(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_detail(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_detail(item) for item in value)
    return value is not None and value != ""


def _estimator_params(code_text: str, estimator_name: str) -> list[str]:
    match = re.search(rf"{re.escape(estimator_name)}\s*\((?P<body>.*?)\)", code_text, flags=re.DOTALL)
    if not match:
        return []
    body = match.group("body")
    scalar_constants = _scalar_constants_from_text(code_text)
    params: list[str] = []
    for key in ["n_estimators", "max_depth", "min_samples_leaf", "max_iter", "solver", "random_state", "n_jobs"]:
        param = re.search(rf"{key}\s*=\s*([^,\n\)]+)", body)
        if param:
            value = param.group(1).strip()
            value = scalar_constants.get(value, value)
            params.append(f"{key}={value}")
    return params


def _scalar_constants_from_text(code_text: str) -> dict[str, str]:
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return {
            name: value.strip()
            for name, value in re.findall(
                r"(?m)^([A-Z][A-Z0-9_]*)\s*=\s*([^#\n]+)$",
                code_text,
            )
        }
    constants: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or not target.id.isupper():
                continue
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, (int, float, str, bool)):
                constants[target.id] = repr(value.value) if isinstance(value.value, str) else str(value.value)
    return constants


def _constant_string_value(code_files: list[tuple[str, str]], constant_name: str) -> str | None:
    for _, text in code_files:
        tree = _parse_ast(text)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == constant_name for target in node.targets):
                continue
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
    return None


def _path_constant_value(code_files: list[tuple[str, str]], constant_name: str) -> str | None:
    for _, text in code_files:
        tree = _parse_ast(text)
        if tree is None:
            continue
        path_constants: dict[str, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if not names:
                continue
            value = _path_expr_to_string(node.value, path_constants)
            if value:
                for name in names:
                    path_constants[name] = value
                    if name == constant_name:
                        return value
    return None


def _path_expr_to_string(node: ast.AST, constants: dict[str, str] | None = None) -> str | None:
    constants = constants or {}
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path":
        if node.args:
            return _path_expr_to_string(node.args[0], constants)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _path_expr_to_string(node.left, constants)
        right = _path_expr_to_string(node.right, constants)
        if left and right:
            return f"{left.rstrip('/')}/{right.lstrip('/')}"
        return right or left
    return None


def _parse_ast(text: str) -> ast.AST | None:
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


def _stage_descriptions() -> dict[str, dict[str, Any]]:
    return {
        "imports_setup": {
            "role": "실험 실행에 필요한 라이브러리, 경로, 설정값을 준비합니다.",
            "reason": "모든 실행 파이프라인은 import와 workspace 경로/config 초기화가 필요합니다.",
        },
        "data_load": {
            "role": "원본 train/test 데이터를 읽고 이후 단계에 전달합니다.",
            "reason": "사용자가 제공한 데이터 파일을 읽는 단계입니다.",
            "inputs": ["data/train.csv", "data/test.csv", "workspace data directory"],
            "outputs": ["raw train/test dataframe or dataset objects"],
            "checks": ["파일 존재 여부", "target/id column 확인", "row/column schema 확인"],
        },
        "preprocessing": {
            "role": "원본 데이터를 모델 입력 가능한 형태로 정리합니다.",
            "reason": "결측치, 범주형 변수, 스케일 처리를 명시해야 다음 실험에서 무엇을 바꿀지 판단할 수 있습니다.",
            "inputs": ["raw features"],
            "outputs": ["model-ready features"],
            "checks": ["결측치 처리 방식", "categorical/numeric feature 분리", "train/test transform 일관성"],
        },
        "data_split_cv": {
            "role": "학습/검증 분리 또는 CV 전략을 정의합니다.",
            "reason": "검증 점수의 의미를 판단하려면 split/CV 전략이 명확해야 합니다.",
            "inputs": ["training data", "target"],
            "outputs": ["validation score", "fold scores or holdout score"],
            "checks": ["stratify/group/time split 필요 여부", "random seed", "metric과 split의 적합성"],
        },
        "feature_representation": {
            "role": "모델이 학습할 입력 표현이나 파생 피처를 구성합니다.",
            "reason": "원본 feature를 그대로 쓰지 않고 파생변수, 토큰, 임베딩 등을 만들 때 포함됩니다.",
            "checks": ["생성된 feature 목록", "leakage 가능성", "train/test 동일 적용"],
        },
        "data_augmentation": {
            "role": "학습 데이터에 변형을 적용해 일반화를 돕습니다.",
            "reason": "이미지/시계열 등에서 무작위 변형이 필요할 때 포함됩니다.",
            "excluded_reason": "이번 trial에서는 명시적 augmentation 로직을 찾지 못했습니다.",
        },
        "dataset_dataloader": {
            "role": "배치 단위 학습을 위한 데이터 접근 골격을 제공합니다.",
            "reason": "PyTorch/TensorFlow 등 배치 기반 프레임워크 사용 시 포함됩니다.",
            "excluded_reason": "이번 trial은 sklearn tabular pipeline이라 Dataset/DataLoader가 필요하지 않습니다.",
        },
        "model_definition": {
            "role": "모델 family와 주요 hyperparameter를 정의합니다.",
            "reason": "어떤 모델을 학습했는지 명확해야 성능 변화 원인을 해석할 수 있습니다.",
            "checks": ["model family", "주요 hyperparameter", "pretrained/fine-tuning 여부"],
        },
        "loss_objective": {
            "role": "학습 최적화 목표와 평가 metric의 관계를 명시합니다.",
            "reason": "loss/objective와 competition metric이 맞는지 확인해야 합니다.",
        },
        "training": {
            "role": "모델을 학습하고 재현 가능한 학습 결과를 생성합니다.",
            "reason": "실험 파이프라인에는 모델 학습 단계가 반드시 필요합니다.",
        },
        "training_curve": {
            "role": "epoch별 학습 과정을 기록해 과적합/과소적합을 확인합니다.",
            "reason": "epoch 기반 반복 학습일 때 강력히 권장됩니다.",
            "excluded_reason": "이번 trial은 단일 sklearn estimator 기반이라 training curve를 생성하지 않았습니다.",
        },
        "evaluation": {
            "role": "로컬 검증 metric을 계산하고 기록합니다.",
            "reason": "다음 개선 방향을 판단하려면 metric 기록이 필요합니다.",
        },
        "model_checkpoint": {
            "role": "학습된 모델 또는 checkpoint를 저장합니다.",
            "reason": "재사용, 재현, 롤백, 제출 생성에 필요할 수 있습니다.",
        },
        "test_inference_output": {
            "role": "test set 예측과 제출/출력 파일을 생성합니다.",
            "reason": "대회 제출 또는 결과 검증을 위해 test inference 단계가 필요합니다.",
        },
    }


def render_trial_readme(summary: dict[str, Any]) -> str:
    lines = [
        f"# {summary['competition']} / {summary['trial_id']}",
        "",
        "## Summary",
        "",
        f"- status: {summary.get('status')}",
        f"- metric: {summary.get('metric')}",
        f"- objective: {summary.get('objective')}",
        f"- local_score: {summary.get('local_score')}",
        f"- score_source: {summary.get('score_source')}",
        f"- plan_title: {summary.get('plan_title')}",
        "",
        "## Key Files",
        "",
    ]
    lines.extend(f"- {item}" for item in summary.get("key_files", []) or ["None"])
    lines.extend(["", "## Changed Files", ""])
    lines.extend(f"- {item}" for item in summary.get("changed_files", []) or ["None"])
    lines.extend(["", "## Logs", ""])
    lines.extend(f"- {item}" for item in summary.get("log_paths", []) or ["None"])
    lines.extend(["", "## User View", ""])
    user_view_files = summary.get("user_view_files", [])
    if user_view_files:
        lines.extend(f"- user_view/{item}" for item in user_view_files)
    else:
        lines.append("- Not generated")
    browse_view_files = summary.get("browse_view_files", [])
    lines.extend(["", "## Folder Browsing View", ""])
    if browse_view_files:
        lines.append(f"- runs/{summary['competition']}/{summary['trial_id']}/")
        lines.extend(f"  - {item}" for item in browse_view_files)
    else:
        lines.append("- Not generated")
    moved = summary.get("moved_debug_files", [])
    lines.extend(["", "## Debug Artifacts", ""])
    if moved:
        lines.extend(f"- moved to debug/{Path(item).name}" for item in moved)
    else:
        lines.append("- None moved")
    internal = summary.get("moved_internal_files", [])
    lines.extend(["", "## Internal Artifacts", ""])
    if internal:
        lines.extend(f"- moved to internal/{Path(item).name}" for item in internal)
    else:
        lines.append("- None moved")
    lines.append("")
    return "\n".join(lines)


def _move_debug_files(out_dir: Path) -> list[str]:
    debug_dir = out_dir / "debug"
    moved: list[str] = []
    for name in sorted(DEBUG_FILE_NAMES):
        source = out_dir / name
        if not source.is_file():
            continue
        destination = debug_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        source.replace(destination)
        moved.append(name)
    return moved


def _move_internal_files(out_dir: Path) -> list[str]:
    internal_dir = out_dir / "internal"
    moved: list[str] = []
    for name in sorted(INTERNAL_FILE_NAMES):
        source = out_dir / name
        if not source.is_file():
            continue
        destination = internal_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        source.replace(destination)
        moved.append(name)
    return moved


def _write_user_view(
    out_dir: Path,
    summary: dict[str, Any],
    *,
    allow_api: bool = False,
    plan_translation_client: Any | None = None,
) -> list[str]:
    user_dir = out_dir / "user_view"
    _reset_user_view_dir(out_dir, user_dir)
    copied_files: list[str] = []
    files = render_user_view_files(
        out_dir, summary, copied_files, allow_api=allow_api, plan_translation_client=plan_translation_client
    )
    for name, content in files.items():
        _write_user_markdown(user_dir / name, content)
    return list(files)


def _reset_user_view_dir(out_dir: Path, user_dir: Path) -> None:
    if user_dir.exists():
        if user_dir.parent.resolve() != out_dir.resolve():
            raise ValueError(f"Refusing to reset unexpected user view directory: {user_dir}")
        shutil.rmtree(user_dir)
    user_dir.mkdir(parents=True, exist_ok=True)


def _render_user_readme(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {summary['competition']} / {summary['trial_id']} 사용자용 보기",
            "",
            "이 폴더는 사용자가 바로 확인할 만한 파일만 모아 둔 공간입니다.",
            "내부 JSON, API 요청/응답, 디버그 로그는 상위 폴더의 `internal/` 또는 `debug/`에 보관됩니다.",
            "",
            "## 바로 볼 파일",
            "",
            "- `01_plan.ko.md`: 이번 실험에서 무엇을 하려고 했는지",
            "- `02_pipeline_structure.ko.md`: 노트북처럼 읽는 단계별 파이프라인 구조",
            "- `03_code_pipeline.ko.md`: 어떤 코드 파일이 만들어졌는지",
            "- `04_result.ko.md`: 실행 결과와 점수",
            "- `code/`: 이번 실험에서 생성 또는 수정된 코드 복사본",
            "",
            "## 한눈에 보기",
            "",
            f"- 상태: {summary.get('status')}",
            f"- 평가 지표: {summary.get('metric')}",
            f"- 목표 방향: {summary.get('objective')}",
            f"- 로컬 점수: {summary.get('local_score')}",
            f"- 실험 제목: {summary.get('plan_title')}",
            "",
        ]
    )


def _render_user_plan(out_dir: Path, summary: dict[str, Any]) -> str:
    objective = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Objective")
    rationale = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Rationale")
    notes = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Implementation Notes")
    lines = [
        f"# {summary['trial_id']} 실험 계획",
        "",
        "## 목적",
        "",
        f"- 이번 실험은 `{summary['competition']}`에서 먼저 끝까지 실행되는 기준선 파이프라인을 만드는 단계입니다.",
        f"- 평가 지표는 `{summary.get('metric')}`이고, 목표는 `{summary.get('objective')}`입니다.",
        f"- 실험 제목: {summary.get('plan_title')}",
        "",
        "## 계획 요약",
        "",
        "- 데이터를 읽고 전처리합니다.",
        "- 하나의 단순한 모델 또는 기준선 모델을 학습합니다.",
        "- 로컬 검증 점수를 계산합니다.",
        "- 예측 결과와 실행 로그를 남깁니다.",
        "",
    ]
    if objective:
        lines.extend(["## 원문 계획의 목적", "", objective, ""])
    if rationale:
        lines.extend(["## 원문 판단 근거", "", rationale, ""])
    if notes:
        lines.extend(["## 구현 메모", "", notes, ""])
    lines.extend(
        [
            "## 다음에 확인할 것",
            "",
            "- `02_pipeline_structure.ko.md`에서 단계별 파이프라인 구조를 확인합니다.",
            "- `03_code_pipeline.ko.md`에서 실제 코드 구성을 확인합니다.",
            "- `04_result.ko.md`에서 실행 결과와 점수를 확인합니다.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_user_pipeline_structure(out_dir: Path, summary: dict[str, Any]) -> str:
    structure = _read_json(out_dir / "internal" / "pipeline_structure.json")
    stages = structure.get("stages", []) if isinstance(structure, dict) else []
    lines = [
        f"# {summary['trial_id']} 파이프라인 구조 명세",
        "",
        "이 문서는 `.ipynb`를 별도로 만들지 않고도 노트북처럼 위에서 아래로 파이프라인을 읽을 수 있게 만든 구조 명세입니다.",
        "실제 실행과 수정은 `.py` 파일 기준으로 유지하고, 이 문서는 사용자 이해와 다음 trial의 에이전트 컨텍스트로 함께 사용됩니다.",
        "",
        "## 요약",
        "",
        f"- competition: {summary['competition']}",
        f"- metric: {summary.get('metric')}",
        f"- objective: {summary.get('objective')}",
        f"- project_root: {summary.get('project_root')}",
        f"- machine-readable source: `{summary.get('pipeline_structure_file')}`",
        "",
        "## 단계별 구조",
        "",
    ]
    for index, stage in enumerate(stages, 1):
        included = "포함" if stage.get("included") else "제외/미탐지"
        required = "필수" if stage.get("required") else "조건부"
        lines.extend(
            [
                f"### {index}. {stage.get('name')}",
                "",
                f"- 상태: {included}",
                f"- 구분: {required}",
                f"- 역할: {stage.get('role')}",
                f"- 근거: {stage.get('reason')}",
                "- 코드 위치:",
            ]
        )
        lines.extend(f"  - `{item}`" for item in stage.get("code_locations", []) or ["미탐지"])
        lines.append("- 입력:")
        lines.extend(f"  - {item}" for item in stage.get("inputs", []) or ["미정"])
        lines.append("- 출력:")
        lines.extend(f"  - {item}" for item in stage.get("outputs", []) or ["미정"])
        lines.append("- 확인 포인트:")
        lines.extend(f"  - {item}" for item in stage.get("checks", []) or ["미정"])
        handles = stage.get("improvement_handles", [])
        if handles:
            lines.append("- 다음 trial 개선 축:")
            lines.extend(f"  - {item}" for item in handles)
        lines.append("")
    return "\n".join(lines)


def _render_user_code_pipeline(summary: dict[str, Any], copied_files: list[str]) -> str:
    project_root = summary.get("project_root") or "unknown"
    lines = [
        f"# {summary['trial_id']} 코드 파이프라인",
        "",
        "## 코드 위치",
        "",
        f"- 원본 workspace: `{project_root}`",
        "- 사용자 확인용 코드 복사본: `code/`",
        "",
        "## 이번 실험에서 변경된 파일",
        "",
    ]
    for item in summary.get("changed_files", []) or ["None"]:
        lines.append(f"- `{item}`")
    lines.extend(["", "## 복사된 코드 파일", ""])
    if copied_files:
        lines.extend(f"- `code/{item}`" for item in copied_files)
    else:
        lines.append("- 복사된 코드 파일이 없습니다. 상위 trial README의 Changed Files를 확인하세요.")
    lines.extend(
        [
            "",
            "## 읽는 순서",
            "",
            "1. `train_step.py`: 학습과 검증 점수 생성",
            "2. `predict_step.py`: 예측 및 제출 형식 파일 생성",
            "3. `test_step.py`: 실행 전후 기본 검증",
            "4. `src/` 아래 파일: 재사용되는 전처리/모델 파이프라인",
            "",
        ]
    )
    return "\n".join(lines)


def _render_user_result(summary: dict[str, Any]) -> str:
    lines = [
        f"# {summary['trial_id']} 실행 결과",
        "",
        "## 결과 요약",
        "",
        f"- 상태: {summary.get('status')}",
        f"- workspace 실행 상태: {summary.get('workspace_status')}",
        f"- metrics 수집 상태: {summary.get('metrics_collection_status')}",
        f"- 평가 지표: {summary.get('metric')}",
        f"- 목표 방향: {summary.get('objective')}",
        f"- 로컬 점수: {summary.get('local_score')}",
        f"- 점수 출처: {summary.get('score_source')}",
        "",
        "## 실행 로그",
        "",
    ]
    lines.extend(f"- `{item}`" for item in summary.get("log_paths", []) or ["None"])
    lines.extend(
        [
            "",
            "## 해석",
            "",
            "- 이번 trial은 코드 작성, 로컬 실행, metric 수집까지 한 번 이어지는지 확인하는 1회 루프입니다.",
            "- 점수가 높고 낮은지보다, 계획에서 코드 작성과 실행 결과 기록까지 끊기지 않았는지가 이번 단계의 핵심입니다.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_user_readme(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {summary['competition']} / {summary['trial_id']} 사용자용 보기",
            "",
            "이 폴더는 사용자가 바로 확인할 만한 실험 산출물만 모아둔 공간입니다.",
            "상세 JSON, API 요청/응답, 디버그 로그는 원본 trial 폴더의 `internal/`, `debug/`에 보관됩니다.",
            "",
            "## 바로 볼 파일",
            "",
            "- `01_plan.ko.md`: 이번 실험 계획과 실제 구현된 핵심 선택",
            "- `02_pipeline_structure.ko.md`: 단계별 파이프라인 구조와 실제 적용 내용",
            "- `03_code_pipeline.ko.md`: 어떤 코드 파일이 만들어졌는지",
            "- `04_result.ko.md`: 실행 결과와 점수",
            "- `code/`: 이번 실험에서 생성 또는 수정된 코드 복사본",
            "",
            "## 한눈에 보기",
            "",
            f"- 상태: {summary.get('status')}",
            f"- 평가 지표: {summary.get('metric')}",
            f"- 목표 방향: {summary.get('objective')}",
            f"- 로컬 점수: {summary.get('local_score')}",
            f"- 실험 제목: {summary.get('plan_title')}",
            "",
        ]
    )


def _render_user_plan(out_dir: Path, summary: dict[str, Any]) -> str:
    objective = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Objective")
    rationale = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Rationale")
    notes = _read_markdown_section(out_dir / "demo_experiment_plan.md", "Implementation Notes")
    choices = _implemented_choice_lines(out_dir)
    lines = [
        f"# {summary['trial_id']} 실험 계획",
        "",
        "## 목적",
        "",
        f"- 이번 실험은 `{summary['competition']}`에서 처음 끝까지 실행되는 기준 파이프라인을 만드는 단계입니다.",
        f"- 평가 지표는 `{summary.get('metric')}`이고, 목표 방향은 `{summary.get('objective')}`입니다.",
        f"- 실험 제목: {summary.get('plan_title')}",
        "",
        "## 이번 실험에서 실제 구현된 핵심 선택",
        "",
    ]
    lines.extend(f"- {item}" for item in choices or ["아직 구체 구현 선택을 추출하지 못했습니다."])
    if objective:
        lines.extend(["", "## 원문 계획의 목적", "", objective])
    if rationale:
        lines.extend(["", "## 원문 판단 근거", "", rationale])
    if notes:
        lines.extend(["", "## 구현 메모", "", notes])
    lines.extend(
        [
            "",
            "## 다음에 확인할 것",
            "",
            "- `02_pipeline_structure.ko.md`에서 단계별로 실제 적용된 split, 전처리, 피처, 모델을 확인합니다.",
            "- `03_code_pipeline.ko.md`에서 실제 코드 파일 구성을 확인합니다.",
            "- `04_result.ko.md`에서 실행 결과와 점수를 확인합니다.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_user_pipeline_structure(out_dir: Path, summary: dict[str, Any]) -> str:
    structure = _read_json(out_dir / "internal" / "pipeline_structure.json")
    stages = structure.get("stages", []) if isinstance(structure, dict) else []
    lines = [
        f"# {summary['trial_id']} 파이프라인 구조 명세",
        "",
        "이 문서는 `.ipynb`를 별도로 만들지 않아도, 위에서 아래로 읽으면 이번 실험의 파이프라인 순서와 각 단계에서 실제 적용된 기법을 볼 수 있도록 만든 사용자용 명세입니다.",
        "실제 실행 코드는 `.py` 파일이 source of truth이며, 이 문서는 사용자가 이해하고 다음 trial의 컨텍스트로 재사용하기 위한 요약입니다.",
        "",
        "## 요약",
        "",
        f"- competition: {summary['competition']}",
        f"- metric: {summary.get('metric')}",
        f"- objective: {summary.get('objective')}",
        f"- project_root: {summary.get('project_root')}",
        f"- machine-readable source: `{summary.get('pipeline_structure_file')}`",
        "",
        "## 단계별 구조",
        "",
    ]
    for index, stage in enumerate(stages, 1):
        included = "포함" if stage.get("included") else "제외/미탑재"
        required = "필수" if stage.get("required") else "조건부"
        lines.extend(
            [
                f"### {index}. {stage.get('name')}",
                "",
                f"- 상태: {included}",
                f"- 구분: {required}",
                f"- 역할: {stage.get('role')}",
                f"- 판단 근거: {stage.get('reason')}",
                "- 이번 실험에서 실제 적용한 내용:",
            ]
        )
        lines.extend(f"  - {item}" for item in stage.get("actual_applied", []) or ["구체 적용 내용을 추출하지 못했습니다."])
        lines.append("- 코드 위치:")
        lines.extend(f"  - `{item}`" for item in stage.get("code_locations", []) or ["미탑재"])
        handles = stage.get("improvement_handles", [])
        if handles:
            lines.append("- 다음 trial에서 바꿀 수 있는 축:")
            lines.extend(f"  - {item}" for item in handles)
        checks = stage.get("checks", [])
        if checks:
            lines.append("- 확인 포인트:")
            lines.extend(f"  - {item}" for item in checks)
        lines.append("")
    return "\n".join(lines)


def _implemented_choice_lines(out_dir: Path) -> list[str]:
    structure = _read_json(out_dir / "internal" / "pipeline_structure.json")
    stages = structure.get("stages", []) if isinstance(structure, dict) else []
    focus_ids = {
        "data_split_cv": "검증",
        "preprocessing": "전처리",
        "feature_representation": "피처/표현",
        "model_definition": "모델",
        "evaluation": "평가",
        "test_inference_output": "출력",
    }
    lines: list[str] = []
    for stage in stages:
        label = focus_ids.get(stage.get("id"))
        if not label:
            continue
        actual = stage.get("actual_applied") or []
        if not actual:
            continue
        lines.append(f"{label}: {actual[0]}")
    return lines


def _copy_user_code_files(user_dir: Path, summary: dict[str, Any]) -> list[str]:
    snapshot = _code_files_from_saved_snapshot(summary) or _code_files_from_coding_result(summary)
    project_root = summary.get("project_root")
    code_dir = user_dir / "code"
    _reset_user_code_dir(user_dir, code_dir)
    if snapshot:
        copied: list[str] = []
        for path, content in snapshot:
            relative = _safe_relative_file(path)
            if relative is None:
                continue
            destination = code_dir / Path(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_text(destination, content)
            copied.append(relative.as_posix())
        return copied
    if not project_root:
        return []
    root = Path(str(project_root))
    if not root.is_dir():
        return []
    copied: list[str] = []
    for item in summary.get("changed_files", []):
        relative = _safe_relative_file(item)
        if relative is None:
            continue
        source = root / Path(*relative.parts)
        if not source.is_file():
            continue
        destination = code_dir / Path(*relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(relative.as_posix())
    return copied


def _reset_user_code_dir(user_dir: Path, code_dir: Path) -> None:
    if code_dir.exists() and code_dir.parent.resolve() == user_dir.resolve():
        shutil.rmtree(code_dir)
    code_dir.mkdir(parents=True, exist_ok=True)


def _safe_relative_file(value: Any) -> PurePosixPath | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.replace("\\", "/").strip("/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return None
    return path


def _read_markdown_section(path: Path, heading: str) -> str:
    text = read_text(path, default="")
    if not text:
        return ""
    marker = f"## {heading}"
    if marker not in text:
        return ""
    rest = text.split(marker, 1)[1]
    section = rest.split("\n## ", 1)[0].strip()
    return section


def _load_execution_profile(competition: str) -> dict[str, Any]:
    profile = simple_yaml.load(competition_dir(competition) / "execution_profile.yaml", default={})
    return profile if isinstance(profile, dict) else {}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_plan_title(out_dir: Path) -> str | None:
    text = (out_dir / "next_experiment.md").read_text(encoding="utf-8") if (out_dir / "next_experiment.md").exists() else ""
    for line in text.splitlines():
        if line.startswith("- title:"):
            return line.split(":", 1)[1].strip()
    return None


def _workspace_log_paths(workspace_run: dict[str, Any]) -> list[str]:
    return [
        item.get("log_path")
        for item in workspace_run.get("command_results", [])
        if isinstance(item, dict) and item.get("log_path")
    ]


def _key_files(out_dir: Path) -> list[str]:
    candidates = [
        "next_experiment.md",
        "workspace_coding_result.md",
        "workspace_run.md",
        "metrics_collection.md",
        "demo_cycle_record.md",
        "workspace_result_cycle.md",
        "workspace_after_coding_cycle.md",
        "metrics.json",
        "submit_manifest.md",
        "submission_run.md",
        "submission_result.md",
    ]
    return [name for name in candidates if (out_dir / name).exists()]


def _write_browse_view(competition: str, trial_id: str, out_dir: Path, summary: dict[str, Any]) -> list[str]:
    """Mirror the compact user view into runs/ for direct folder browsing."""
    source = out_dir / "user_view"
    browse_root = paths.project_root() / "runs" / competition
    browse_dir = browse_root / trial_id
    _reset_browse_dir(browse_root, browse_dir)
    copied: list[str] = []
    if source.is_dir():
        for item in source.rglob("*"):
            if not item.is_file():
                continue
            relative = item.relative_to(source)
            destination = browse_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied.append(relative.as_posix())
    write_compact_browse_index(competition, browse_root)
    return sorted(copied)


def _write_user_markdown(path: Path, content: str) -> None:
    """Write human-facing Korean markdown so Windows PowerShell detects UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8-sig")


def _reset_browse_dir(browse_root: Path, browse_dir: Path) -> None:
    browse_root.mkdir(parents=True, exist_ok=True)
    if browse_dir.exists():
        if browse_dir.parent.resolve() != browse_root.resolve():
            raise ValueError(f"Refusing to reset unexpected browse directory: {browse_dir}")
        shutil.rmtree(browse_dir)
    browse_dir.mkdir(parents=True, exist_ok=True)


def _write_browse_index(competition: str, browse_root: Path) -> None:
    trials = sorted(path.name for path in browse_root.iterdir() if path.is_dir())
    lines = [
        f"# {competition} 실험 보기",
        "",
        "이 폴더는 SFTP나 파일 탐색기로 바로 확인하기 위한 사용자용 보기 폴더입니다.",
        "에이전트 내부 원본 기록은 `experiments/`와 `memory/`에 계속 보존됩니다.",
        "",
        "## Trial 목록",
        "",
    ]
    lines.extend(f"- `{trial}/`" for trial in trials)
    lines.append("")
    write_text(browse_root / "README.ko.md", "\n".join(lines))


def _render_browse_paths(
    competition: str,
    trial_id: str,
    out_dir: Path,
    browse_dir: Path,
    summary: dict[str, Any],
) -> str:
    project = summary.get("project_root") or "unknown"
    logs = summary.get("log_paths", []) or []
    lines = [
        f"# {competition} / {trial_id} 경로 안내",
        "",
        "## 이 폴더의 역할",
        "",
        "이 폴더는 사람이 빠르게 확인하기 위한 복사본입니다.",
        "실행 코드 원본, 실험 원본 기록, 장기 memory는 아래 위치에 따로 남아 있습니다.",
        "",
        "## 주요 위치",
        "",
        f"- 보기용 폴더: `{browse_dir}`",
        f"- 실험 원본 기록: `{out_dir}`",
        f"- 실행 workspace: `{project}`",
        f"- 장기 memory: `{paths.project_root() / 'memory' / competition}`",
        "",
        "## 추천 확인 순서",
        "",
        "1. `01_plan.ko.md`: 이번 실험 계획",
        "2. `02_pipeline_structure.ko.md`: 단계별 파이프라인 구조",
        "3. `03_code_pipeline.ko.md`: 코드 파일 구성",
        "4. `04_result.ko.md`: 실행 결과와 점수",
        "5. `05_submission.ko.md`: 제출 준비 상태와 다음 조치",
        "6. `code/`: 이번 trial에서 생성 또는 수정된 코드 복사본",
        "",
        "## 실행 로그",
        "",
    ]
    lines.extend(f"- `{item}`" for item in logs) if logs else lines.append("- 기록된 로그 경로가 없습니다.")
    lines.append("")
    return "\n".join(lines)
