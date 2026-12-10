"""One execution path for a trial.

Every caller -- a fresh trial, a retry, a resumed run -- goes through
``run_trial``. That is deliberate. The previous constant-predictor check lived
inside the coding function, so resuming an already-completed trial skipped it
entirely and a predictor returning the same answer for every sample was
recorded as a result twice.

The order below is also deliberate: the artifacts are written last, after the
observations pass. A trial whose predictions cannot respond to anything
produces no metrics file, so nothing downstream has a score to record.
"""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import metrics as metrics_module
from .contract import (
    ContractViolation,
    DEFAULT_HOLDOUT_RATIO,
    DEFAULT_SEED,
    LOADER_MODULE,
    MODEL_MODULE,
)
from .observation import RunObservation
from .runner_script import build_runner_source
from .submission_writer import write_submission
from .verification import read_template_ids, verify_test_ids


CONSTANT_PREDICTION_ISSUE = "predict_ignores_input:same_output_for_every_sample"


def run_trial(
    project_root: Path | str,
    python: str,
    *,
    data_dir: Path | str,
    metric: "str | metrics_module.MetricSpec",
    outputs_dir: Path | str | None = None,
    submission_template: Path | str | None = None,
    loader_module: str = LOADER_MODULE,
    model_module: str = MODEL_MODULE,
    holdout_ratio: float = DEFAULT_HOLDOUT_RATIO,
    seed: int = DEFAULT_SEED,
    allow_constant_predictions: bool = False,
    metric_confidence: str | None = None,
    timeout: int = 1800,
    split_strategy: str = 'random',
    time_key: str | None = None,
    metric_context_keys: list[str] | None = None,
    write_submission_artifact: bool = True,
    group_key: str | None = None,
    classification_labels: list | None = None,
    additional_metrics: list[str] | None = None,
    progress_context: dict | None = None,
    trial_directory: Path | str | None = None,
    competition: str | None = None,
    trial_id: str | None = None,
    execution_model: str = "contract",
) -> dict[str, Any]:
    """Fit, predict, score and write this trial's artifacts.

    `allow_constant_predictions` is the caller's decision, not the core's: a
    first trial is legitimately a constant submission-format baseline, while a
    trial meant to build on a previous one is not.

    `trial_directory` is optional and off by default: when a caller supplies
    it (together with `competition` and `trial_id`), every attempt is
    journaled durably through `RunObservation` -- real stage events, the
    split's group-overlap check, prediction diagnostics and the model the
    child actually fit, not just a score at the end. Without it this function
    behaves exactly as before; execution_core stays usable and testable with
    no knowledge of a caller's trial layout.
    """
    root = Path(project_root)
    outputs = Path(outputs_dir) if outputs_dir else root / "outputs"
    observation = None
    if trial_directory is not None:
        observation = RunObservation(
            trial_directory, competition=competition, trial_id=trial_id, execution_model=execution_model,
        )
    if observation: observation.summary['progress_context']=progress_context or {}
    result: dict[str, Any] = {
        "status": "blocked",
        "metric": metric if isinstance(metric, str) else metric.name,
        "cv_score": None,
        "issues": [],
        "project_root": str(root),
        "attempt_id": observation.attempt_id if observation else None,
        "competition": competition,
        "trial_id": trial_id,
        # Travels with the score all the way to the artifacts: how much a
        # number can be leaned on is part of the number.
        "metric_confidence": metric_confidence,
        'metric_context_keys': list(metric_context_keys or []),
        "_outputs_dir": str(outputs),
    }

    if observation: observation.emit("preflight","started",task_name="실행 입력·평가 조건 확인")
    missing = [module for module in (loader_module, model_module) if not (root / f"{module}.py").is_file()]
    if missing:
        result["issues"] = [f"missing_module:{name}" for name in missing]
        result["next_action"] = "generate-missing-module"
        return _finish_result(result, observation)
    try:
        metric_spec = metrics_module.resolve(metric)
    except KeyError:
        result["issues"] = [f"unknown_metric:{result['metric']}"]
        result["next_action"] = "register-competition-metric"
        return _finish_result(result, observation)

    if observation: observation.emit("preflight","completed",task_name="실행 입력·평가 조건 확인")
    child = _run_child(
        root,
        python,
        data_dir=data_dir,
        loader_module=loader_module,
        model_module=model_module,
        holdout_ratio=holdout_ratio,
        seed=seed,
        timeout=timeout,
        split_strategy=split_strategy,
        time_key=time_key,
        metric_context_keys=metric_context_keys or [],
        write_submission_artifact=write_submission_artifact,
        group_key=group_key,
        observation=observation,
    )
    result["child"] = {key: value for key, value in child.items() if key not in _BULK_KEYS}
    result["fit_seconds"] = child.get("fit_seconds")
    if not child.get("ok"):
        result["status"] = "failed"
        result["failed_stage"] = child.get("stage")
        result["error"] = child.get("error")
        result['child_returncode'] = child.get('returncode')
        result["issues"] = [f"execution_failed:{child.get('stage') or 'unknown'}"]
        result["next_action"] = "fix-model-code"
        return _finish_result(result, observation)

    try:
        target_keys = _target_keys(child) if write_submission_artifact else list(child["label_keys"])
    except ContractViolation as violation:
        result["status"] = "failed"
        result["failed_stage"] = "loader_declarations"
        result["error"] = str(violation)
        result["issues"] = ["loader_declarations_inconsistent"]
        result["next_action"] = "fix-data-loader"
        return _finish_result(result, observation)

    # The loader is the one place that knows this competition's layout, so its
    # output is checked against an anchor the competition itself supplies. A
    # loader reading the wrong files otherwise produces a perfectly plausible
    # score.
    template_check = _verify_against_template(child, submission_template if write_submission_artifact else None)
    result["template_verification"] = template_check
    if template_check.get("issues"):
        result["status"] = "failed"
        result["failed_stage"] = "loader_anchor"
        result["issues"] = template_check["issues"]
        result["next_action"] = "fix-data-loader"
        return _finish_result(result, observation)

    distinct = _distinct_predictions(child["holdout_predictions"])
    result["distinct_holdout_predictions"] = distinct
    result["split"] = child.get("split")
    result["holdout_count"] = child["n_holdout"]
    result["n_train"] = child["n_train"]
    result["n_test"] = child["n_test"]
    result["fit_returned"] = child.get("fit_returned")

    # Observed, not inferred. A constant predictor is syntactically legal under
    # any contract, so no signature can rule it out -- only running it can.
    if distinct < 2 and child["n_holdout"] >= 2 and not allow_constant_predictions:
        result["status"] = "blocked_constant_predictor"
        result["issues"] = [CONSTANT_PREDICTION_ISSUE]
        result["next_action"] = "make-predict-use-its-input"
        return _finish_result(result, observation)

    if observation: observation.emit("score", "started", details={"metric":result["metric"]})
    try:
        score = metrics_module.compute(metric_spec, child["holdout_predictions"], child["truths"], target_keys)
        if classification_labels:
            result['classification_report'] = metrics_module.classification_report(
                child['holdout_predictions'], child['truths'], target_keys, classification_labels,
            )
            if metric_spec.name == 'macro_f1':
                score = result['classification_report']['macro_f1']
    except (ValueError, KeyError) as error:
        result["status"] = "failed"
        result["failed_stage"] = "score"
        result["error"] = f"{type(error).__name__}: {error}"
        result["issues"] = ["scoring_failed"]
        result["next_action"] = "fix-model-output-shape"
        return _finish_result(result, observation)

    if additional_metrics:
        result['metrics'] = {}
        result['unmeasured_metrics'] = []
        for name in dict.fromkeys(additional_metrics):
            try:
                result['metrics'][name] = metrics_module.compute(name, child['holdout_predictions'], child['truths'], target_keys)
            except (KeyError, ValueError, TypeError, ArithmeticError):
                result['unmeasured_metrics'].append(name)

    if observation: observation.emit("score", "completed", details={"metric":result["metric"], "cv_score":score})

    if write_submission_artifact:
        try:
            result["submission"] = write_submission(
                outputs / "submission.csv",
                columns=child["submission_columns"],
                id_column=child["id_column"],
                ids=child["test_ids"],
                predictions=child["test_predictions"],
            )
        except ContractViolation as violation:
            result["status"] = "failed"
            result["failed_stage"] = "submission"
            result["error"] = str(violation)
            result["issues"] = ["submission_write_failed"]
            result["next_action"] = "fix-model-output-shape"
            return _finish_result(result, observation)

    result["cv_score"] = score
    result["objective"] = metric_spec.objective
    result["metrics_path"] = str(_write_metrics(outputs, result, child))
    result["status"] = "completed"
    result["next_action"] = "collect-metrics"
    return _finish_result(result, observation)


_BULK_KEYS = {"truths", "holdout_predictions", "test_predictions", "test_ids"}


def _run_child(
    root: Path,
    python: str,
    *,
    data_dir: Path | str,
    loader_module: str,
    model_module: str,
    holdout_ratio: float,
    seed: int,
    timeout: int,
    split_strategy: str = 'random',
    time_key: str | None = None,
    metric_context_keys: list[str] | None = None,
    write_submission_artifact: bool = True,
    group_key: str | None = None,
    observation: "RunObservation | None" = None,
) -> dict[str, Any]:
    core_path = str(Path(__file__).resolve().parent.parent)
    with tempfile.TemporaryDirectory() as workdir:
        out_path = Path(workdir) / "result.json"
        script_path = Path(workdir) / "execution_core_runner.py"
        script_path.write_text(
            build_runner_source(
                core_path=core_path,
                out_path=str(out_path),
                data_dir=str(data_dir),
                loader_module=loader_module,
                model_module=model_module,
                holdout_ratio=holdout_ratio,
                seed=seed,
                split_strategy=split_strategy,
                time_key=time_key,
                metric_context_keys=metric_context_keys,
                write_submission_artifact=write_submission_artifact,
                group_key=group_key,
                # Absolute: the child runs with cwd=root, not this process's
                # cwd, so a relative trial_directory would otherwise resolve
                # to the wrong place inside the child and silently write its
                # diagnostics nowhere the parent ever looks.
                observation_dir=str(observation.directory.resolve()) if observation is not None else None,
                progress_context=observation.summary.get("progress_context",{}) if observation is not None else {},
            ),
            encoding="utf-8",
        )
        if observation is not None:
            # Real-time: the child's stage events and any model-reported progress
            # are drained as they happen, not collected in one lump at exit.
            capture = observation.capture([python, str(script_path)], cwd=str(root), timeout=timeout, name="contract")
            if capture["timed_out"]:
                return {"ok": False, "stage": "timeout", "error": f"exceeded {timeout}s"}
            if not out_path.is_file():
                return {
                    "ok": False,
                    "stage": "child_process",
                    "error": (capture["stderr_tail"] or capture["stdout_tail"] or "child produced no result").strip()[-4000:],
                    "returncode": capture["returncode"],
                }
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                return {"ok": False, "stage": "child_result", "error": f"unreadable result: {error}"}
            payload["stdout_tail"] = capture["stdout_tail"]
            return payload
        try:
            completed = subprocess.run(
                [python, str(script_path)],
                cwd=str(root),
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "timeout", "error": f"exceeded {timeout}s"}
        if not out_path.is_file():
            # The child died before it could report -- a segfault, an OOM kill,
            # or an interpreter-level failure. Its stderr is all we have.
            return {
                "ok": False,
                "stage": "child_process",
                "error": (completed.stderr or completed.stdout or "child produced no result").strip()[-4000:],
                "returncode": completed.returncode,
            }
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            return {"ok": False, "stage": "child_result", "error": f"unreadable result: {error}"}
    payload["stdout_tail"] = (completed.stdout or "")[-2000:]
    return payload


_DIAGNOSTIC_ARTIFACTS = (
    "pipeline_summary.json",
    "split_manifest.json",
    "sample_assignments.csv",
    "validation_predictions.csv",
    "prediction_format_check.csv",
)


def _finish_result(result: dict[str, Any], observation: "RunObservation | None") -> dict[str, Any]:
    """Close out the attempt journal and copy its diagnostics to `outputs/`.

    Every `return result` in `run_trial` goes through here so an attempt is
    never left marked "running" by an early return, and the files a trial's
    plan promises (split_manifest.json, pipeline_summary.json, ...) land next
    to metrics.json -- the one path every downstream reader already uses --
    on both a completed and a failed run, since a failure's own diagnostics
    are often exactly what explains it.
    """
    outputs_dir = result.pop("_outputs_dir", None)
    if observation is None:
        return result
    result["observation"] = observation.finish(
        result.get("status", "blocked"),
        cv_score=result.get("cv_score"),
        metric=result.get("metric"),
        objective=result.get("objective"),
        issues=result.get("issues"),
        failed_stage=result.get("failed_stage"),
        error=result.get("error"),
    )
    if outputs_dir:
        outputs_path = Path(outputs_dir)
        outputs_path.mkdir(parents=True, exist_ok=True)
        for name in _DIAGNOSTIC_ARTIFACTS:
            source = observation.directory / name
            if source.is_file():
                try:
                    outputs_path.joinpath(name).write_bytes(source.read_bytes())
                except OSError:
                    pass
    return result


def _target_keys(child: dict[str, Any]) -> list[str]:
    """The keys predict() must produce, cross-checked against both declarations.

    Requiring label_keys() and the submission's non-id columns to agree is a
    real constraint on the loader, and a deliberate one: it collapses "what the
    model is scored on" and "what gets submitted" into one set of names, so a
    model can never be scored on one thing and submitted for another.
    """
    label_keys = list(child["label_keys"])
    submission_targets = [c for c in child["submission_columns"] if c != child["id_column"]]
    if set(label_keys) != set(submission_targets):
        raise ContractViolation(
            f"label_keys() {sorted(label_keys)} does not match the submission's non-id columns "
            f"{sorted(submission_targets)}; they must name the same values."
        )
    return submission_targets


def _verify_against_template(
    child: dict[str, Any], submission_template: Path | str | None
) -> dict[str, Any]:
    """Check the loader's test ids against the competition's own template.

    A caller with no template declares that by passing None; the skip is
    recorded rather than assumed, so an unverified run is visible in the
    result instead of looking identical to a verified one.
    """
    if submission_template is None:
        return {"status": "skipped", "reason": "no_template_declared", "issues": []}
    path = Path(submission_template)
    if not path.is_file():
        return {
            "status": "failed",
            "reason": "template_not_found",
            "template": str(path),
            "issues": [f"submission_template_not_found:{path.name}"],
        }
    try:
        template_ids = read_template_ids(path, child["id_column"])
    except (ValueError, OSError, csv.Error) as error:
        return {
            "status": "failed",
            "reason": f"{type(error).__name__}: {error}",
            "template": str(path),
            "issues": ["submission_template_unreadable"],
        }
    issues = verify_test_ids(child["test_ids"], template_ids)
    return {
        "status": "failed" if issues else "verified",
        "template": str(path),
        "template_rows": len(template_ids),
        "loaded_rows": len(child["test_ids"]),
        "issues": issues,
    }


def _distinct_predictions(predictions: list[Any]) -> int:
    return len({json.dumps(prediction, sort_keys=True, default=str) for prediction in predictions})


def _write_metrics(outputs: Path, result: dict[str, Any], child: dict[str, Any]) -> Path:
    """Written by the framework, from the score the framework computed.

    Same path and same keys as the old agent-written artifact, so the metrics
    collector, the state DB and the dashboard keep working untouched.
    """
    path = outputs / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "attempt_id": result.get('attempt_id'),
                "competition": result.get('competition'),
                "trial_id": result.get('trial_id'),
                "cv_score": result["cv_score"],
                "metric": result["metric"],
                "objective": result["objective"],
                "holdout_count": child["n_holdout"],
                "n_train": child["n_train"],
                "n_test": child["n_test"],
                "distinct_holdout_predictions": result["distinct_holdout_predictions"],
                "split": result["split"],
                "metric_confidence": result.get("metric_confidence"),
                "generated_by": "execution_core",
                'metric_context_keys': result.get('metric_context_keys', []),
                "fit_seconds": child.get("fit_seconds"),
                **({"metrics": result["metrics"], "unmeasured_metrics": result["unmeasured_metrics"]} if "metrics" in result else {}),
                **({'classification_report': result['classification_report']} if 'classification_report' in result else {}),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
