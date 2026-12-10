from __future__ import annotations

from .policies import DEFAULT_HIGH_COST_MODEL

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from . import simple_yaml
from .cli_app import check_dacon_submission_limit, set_dacon_submission_limit_override
from .baseline_generator import generate_baseline_pipeline
from .competition_inspector import inspect_competition
from .competition_onboarding import start_competition
from .config_validator import validate_config
from .data_onboarding import profile_competition_data
from .execution_profile import validate_execution_profile
from .aws_path_readiness import validate_aws_path_readiness
from .agents.experiment_runner import apply_patch_plan, create_job, run_local_job
from .agents.coding_handoff import prepare_coding_handoff
from .agents.coding_result_validator import create_dry_run_coding_result, validate_coding_result
from .agents.code_writer_adapter import FileResponseClient, run_code_writer
from .agents.memory import record_user_feedback, remember_trial, request_user_review
from .agents.model_advisor import advise_model_candidates
from .agents.orchestrator import run_auto_research_loop, run_cycle
from .agents.pipeline_planner import plan_pipeline_improvement
from .agents.pipeline_patch_planner import prepare_patch_plan
from .agents.patch_validator import validate_patch_plan
from .agents.policy_gate import decide_human_review, log_llm_decision
from .agents.post_validation_executor import run_after_validation
from .agents.research_planner import propose_next_experiment, propose_plan
from .agents.research_protocol import build_research_protocol
from .agents.result_analyst import diagnose_trial, evaluate_trial
from .agents.review_pack import prepare_review_pack
from .agents.safe_execution_chain import run_safe_execution_chain
from .agents.submission import prepare_submission, record_submission_result, submit_trial
from .agents.validation_command_runner import run_validation_commands
from .graph.research_graph import run_graph_cycle
from .graph.demo_cycle_graph import run_demo_graph_cycle
from .graph.demo_auto_loop import run_demo_graph_auto_loop
from .retrieval.index_builder import build_document_index
from .retrieval.retriever import retrieve_documents
from .state_query import (
    get_experiment_status,
    get_trial_detail,
    list_experiment_statuses,
    render_experiment_status,
    render_experiment_statuses,
    render_trial_detail,
    to_pretty_json,
)
from .state_db_sync import sync_state_db
from .operations import build_operations_status, can_run_next_trial, render_operations_status
from .paths import competition_configs_dir, configs_dir, trial_dir
from .store import init_project
from .workspace_preparer import prepare_workspace
from .workspace_metrics_collector import collect_workspace_metrics
from .workspace_coding_handoff import prepare_workspace_coding_handoff
from .workspace_code_writer import run_workspace_code_writer, validate_workspace_coding_result
from .workspace_after_coding import run_workspace_after_coding
from .workspace_next_gate import plan_next_workspace_trial
from .workspace_result_cycle import process_workspace_result
from .workspace_runner import run_workspace_pipeline
from .demo_one_cycle import render_demo_cycle_cli_summary, run_demo_one_cycle, watch_demo_agent
from .demo_guide import run_demo_guide
from .trial_artifacts import organize_trial_artifacts


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(prog="research-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--competition", required=True)
    p_init.add_argument("--metric", default="unknown")
    p_init.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")

    p_inspect = sub.add_parser("inspect-competition")
    p_inspect.add_argument("--competition", required=True)

    p_start = sub.add_parser("start-competition")
    p_start.add_argument("--competition", required=True)
    p_start.add_argument("--metric", default="unknown")
    p_start.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    p_start.add_argument("--trial", default="trial_001")

    p_prepare_workspace = sub.add_parser("prepare-workspace")
    p_prepare_workspace.add_argument("--competition", required=True)
    p_prepare_workspace.add_argument("--source-path", default=None)
    p_prepare_workspace.add_argument("--topic", default=None)
    p_prepare_workspace.add_argument("--platform", choices=["kaggle", "dacon", "external", "local_research"], default="external")
    p_prepare_workspace.add_argument("--metric", default="unknown")
    p_prepare_workspace.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    p_prepare_workspace.add_argument("--python", dest="python_path", default=None)
    p_prepare_workspace.add_argument("--create-workspace", action="store_true")
    p_prepare_workspace.add_argument("--workspace-root", default=None)
    p_prepare_workspace.add_argument("--target-column", default=None)
    p_prepare_workspace.add_argument("--id-column", default=None)
    p_prepare_workspace.add_argument("--required-data-file", action="append", default=[])
    p_prepare_workspace.add_argument("--execution-model", choices=["contract", "legacy"], default="contract")

    p_profile_data = sub.add_parser("profile-data")
    p_profile_data.add_argument("--competition", required=True)

    p_generate_baseline = sub.add_parser("generate-baseline")
    p_generate_baseline.add_argument("--competition", required=True)
    p_generate_baseline.add_argument("--trial", default="trial_001")

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--competition", required=True)
    p_plan.add_argument("--trial", default="trial_001")

    p_job = sub.add_parser("create-job")
    p_job.add_argument("--competition", required=True)
    p_job.add_argument("--trial", required=True)
    p_job.add_argument("--run-command", dest="run_command", default=None)
    p_job.add_argument("--backend", choices=["local", "colab"], default="local")

    p_run = sub.add_parser("run-local")
    p_run.add_argument("--competition", required=True)
    p_run.add_argument("--trial", required=True)
    p_run.add_argument("--run-command", dest="run_command", default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--competition", required=True)
    p_eval.add_argument("--trial", required=True)

    p_remember = sub.add_parser("remember")
    p_remember.add_argument("--competition", required=True)
    p_remember.add_argument("--trial", required=True)

    p_validate = sub.add_parser("validate-config")
    p_validate.add_argument("--competition", required=True)
    p_validate.add_argument("--trial", required=True)

    p_validate_execution_profile = sub.add_parser("validate-execution-profile")
    p_validate_execution_profile.add_argument("--competition", required=True)

    p_validate_aws_paths = sub.add_parser("validate-aws-paths")
    p_validate_aws_paths.add_argument("--competition", required=True)

    p_run_workspace = sub.add_parser("run-workspace-pipeline")
    p_run_workspace.add_argument("--competition", required=True)
    p_run_workspace.add_argument("--trial", required=True)
    p_run_workspace.add_argument("--run-now", action="store_true")

    p_collect_workspace_metrics = sub.add_parser("collect-workspace-metrics")
    p_collect_workspace_metrics.add_argument("--competition", required=True)
    p_collect_workspace_metrics.add_argument("--trial", required=True)

    p_process_workspace_result = sub.add_parser("process-workspace-result")
    p_process_workspace_result.add_argument("--competition", required=True)
    p_process_workspace_result.add_argument("--trial", required=True)

    p_plan_next_workspace = sub.add_parser("plan-next-workspace-trial")
    p_plan_next_workspace.add_argument("--competition", required=True)
    p_plan_next_workspace.add_argument("--source-trial", required=True)
    p_plan_next_workspace.add_argument("--next-trial", required=True)

    p_prepare_workspace_handoff = sub.add_parser("prepare-workspace-handoff")
    p_prepare_workspace_handoff.add_argument("--competition", required=True)
    p_prepare_workspace_handoff.add_argument("--trial", required=True)

    p_run_workspace_code_writer = sub.add_parser("run-workspace-code-writer")
    p_run_workspace_code_writer.add_argument("--competition", required=True)
    p_run_workspace_code_writer.add_argument("--trial", required=True)
    p_run_workspace_code_writer.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_run_workspace_code_writer.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p_run_workspace_code_writer.add_argument("--allow-api", action="store_true")
    p_run_workspace_code_writer.add_argument("--trial-llm-calls", type=int, default=None)
    p_run_workspace_code_writer.add_argument("--strategy-calls-today", type=int, default=None)
    p_run_workspace_code_writer.add_argument("--mock-response-file", default=None)

    p_validate_workspace_code = sub.add_parser("validate-workspace-coding-result")
    p_validate_workspace_code.add_argument("--competition", required=True)
    p_validate_workspace_code.add_argument("--trial", required=True)

    p_run_workspace_after_coding = sub.add_parser("run-workspace-after-coding")
    p_run_workspace_after_coding.add_argument("--competition", required=True)
    p_run_workspace_after_coding.add_argument("--trial", required=True)
    p_run_workspace_after_coding.add_argument("--run-now", action="store_true")

    p_organize_trial_artifacts = sub.add_parser("organize-trial-artifacts")
    p_organize_trial_artifacts.add_argument("--competition", required=True)
    p_organize_trial_artifacts.add_argument("--trial", required=True)
    p_organize_trial_artifacts.add_argument("--low-cost-user-summary", action="store_true")
    p_organize_trial_artifacts.add_argument("--allow-api", action="store_true")

    p_demo_one_cycle = sub.add_parser("demo-one-cycle")
    p_demo_one_cycle.add_argument("--competition", required=True)
    p_demo_one_cycle.add_argument("--trial", default="trial_001")
    p_demo_one_cycle.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_demo_one_cycle.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p_demo_one_cycle.add_argument("--allow-api", action="store_true")
    p_demo_one_cycle.add_argument("--mock-plan-file", default=None)
    p_demo_one_cycle.add_argument("--mock-response-file", default=None)
    p_demo_one_cycle.add_argument("--run-now", action="store_true")
    p_demo_one_cycle.add_argument("--trial-llm-calls", type=int, default=None)
    p_demo_one_cycle.add_argument("--strategy-calls-today", type=int, default=None)
    p_demo_one_cycle.add_argument("--show-progress", action="store_true")
    p_demo_one_cycle.add_argument("--low-cost-user-summary", action="store_true")

    p_demo_graph_cycle = sub.add_parser("demo-graph-cycle")
    p_demo_graph_cycle.add_argument("--competition", required=True)
    p_demo_graph_cycle.add_argument("--trial", default="trial_001")
    p_demo_graph_cycle.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_demo_graph_cycle.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p_demo_graph_cycle.add_argument("--allow-api", action="store_true")
    p_demo_graph_cycle.add_argument("--mock-plan-file", default=None)
    p_demo_graph_cycle.add_argument("--mock-response-file", default=None)
    p_demo_graph_cycle.add_argument("--run-now", action="store_true")
    p_demo_graph_cycle.add_argument("--trial-llm-calls", type=int, default=None)
    p_demo_graph_cycle.add_argument("--strategy-calls-today", type=int, default=None)
    p_demo_graph_cycle.add_argument("--low-cost-user-summary", action="store_true")

    p_demo_graph_auto_loop = sub.add_parser("demo-graph-auto-loop")
    p_demo_graph_auto_loop.add_argument("--competition", required=True)
    p_demo_graph_auto_loop.add_argument("--start-trial", default="trial_001")
    p_demo_graph_auto_loop.add_argument("--max-trials", type=int, default=3)
    p_demo_graph_auto_loop.add_argument("--stop-no-improvement", type=int, default=3)
    p_demo_graph_auto_loop.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_demo_graph_auto_loop.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p_demo_graph_auto_loop.add_argument("--allow-api", action="store_true")
    p_demo_graph_auto_loop.add_argument("--mock-plan-file", default=None)
    p_demo_graph_auto_loop.add_argument("--mock-response-file", default=None)
    p_demo_graph_auto_loop.add_argument("--run-now", action="store_true")
    p_demo_graph_auto_loop.add_argument("--trial-llm-calls", type=int, default=None)
    p_demo_graph_auto_loop.add_argument("--strategy-calls-today", type=int, default=None)
    p_demo_graph_auto_loop.add_argument("--low-cost-user-summary", action="store_true")

    p_watch_demo_cycle = sub.add_parser("watch-demo-cycle")
    p_watch_demo_cycle.add_argument("--competition", required=True)
    p_watch_demo_cycle.add_argument("--trial", default="trial_001")
    p_watch_demo_cycle.add_argument("--follow", action="store_true")
    p_watch_demo_cycle.add_argument("--interval-seconds", type=float, default=1.0)

    sub.add_parser("demo-guide")

    p_cycle = sub.add_parser("cycle")
    p_cycle.add_argument("--competition", required=True)
    p_cycle.add_argument("--trial", required=True)
    p_cycle.add_argument("--no-job", action="store_true")
    p_cycle.add_argument("--backend", choices=["local", "colab"], default="local")
    p_cycle.add_argument("--run-now", action="store_true")
    p_cycle.add_argument("--run-command", dest="run_command", default=None)
    p_cycle.add_argument("--next-trial", default=None)
    p_cycle.add_argument("--prepare-next-patch", action="store_true")
    p_cycle.add_argument("--apply-next-patch", action="store_true")
    p_cycle.add_argument("--next-run-command", dest="next_run_command", default=None)
    p_cycle.add_argument("--run-safe-chain", action="store_true")
    p_cycle.add_argument("--mock-response-file", default=None)
    p_cycle.add_argument("--safe-chain-model", default=DEFAULT_HIGH_COST_MODEL)
    p_cycle.add_argument("--safe-chain-allow-api", action="store_true")

    p_graph_cycle = sub.add_parser("run-graph-cycle")
    p_graph_cycle.add_argument("--competition", required=True)
    p_graph_cycle.add_argument("--trial", required=True)
    p_graph_cycle.add_argument("--no-job", action="store_true")
    p_graph_cycle.add_argument("--backend", choices=["local", "colab"], default="local")
    p_graph_cycle.add_argument("--run-now", action="store_true")
    p_graph_cycle.add_argument("--run-command", dest="run_command", default=None)
    p_graph_cycle.add_argument("--next-trial", default=None)
    p_graph_cycle.add_argument("--prepare-next-patch", action="store_true")
    p_graph_cycle.add_argument("--apply-next-patch", action="store_true")
    p_graph_cycle.add_argument("--next-run-command", dest="next_run_command", default=None)
    p_graph_cycle.add_argument("--run-safe-chain", action="store_true")
    p_graph_cycle.add_argument("--mock-response-file", default=None)
    p_graph_cycle.add_argument("--safe-chain-model", default=DEFAULT_HIGH_COST_MODEL)
    p_graph_cycle.add_argument("--safe-chain-allow-api", action="store_true")

    p_build_retrieval_index = sub.add_parser("build-retrieval-index")
    p_build_retrieval_index.add_argument("--competition", required=True)

    p_retrieve_documents = sub.add_parser("retrieve-documents")
    p_retrieve_documents.add_argument("--competition", required=True)
    p_retrieve_documents.add_argument("--query", required=True)
    p_retrieve_documents.add_argument("--limit", type=int, default=5)

    p_sync_state_db = sub.add_parser("sync-state-db")
    p_sync_state_db.add_argument("--competition", default=None)
    p_sync_state_db.add_argument("--db-path", default=None)

    p_check_dacon_limit = sub.add_parser("check-dacon-submission-limit")
    p_check_dacon_limit.add_argument("--competition", required=True)

    p_set_dacon_limit = sub.add_parser("set-dacon-submission-limit")
    p_set_dacon_limit.add_argument("--competition", required=True)
    p_set_dacon_limit.add_argument("--value", type=int, default=None)
    p_set_dacon_limit.add_argument("--clear", action="store_true")

    p_list_experiments = sub.add_parser("list-experiments")
    p_list_experiments.add_argument("--db-path", default=None)
    p_list_experiments.add_argument("--sync", action="store_true")
    p_list_experiments.add_argument("--json", action="store_true")

    p_show_experiment = sub.add_parser("show-experiment")
    p_show_experiment.add_argument("--competition", required=True)
    p_show_experiment.add_argument("--db-path", default=None)
    p_show_experiment.add_argument("--sync", action="store_true")
    p_show_experiment.add_argument("--json", action="store_true")

    p_show_trial = sub.add_parser("show-trial")
    p_show_trial.add_argument("--competition", required=True)
    p_show_trial.add_argument("--trial", required=True)
    p_show_trial.add_argument("--db-path", default=None)
    p_show_trial.add_argument("--sync", action="store_true")
    p_show_trial.add_argument("--json", action="store_true")

    p_status = sub.add_parser("status")
    p_status.add_argument("--competition", default=None)
    p_status.add_argument("--db-path", default=None)
    p_status.add_argument("--sync", action="store_true")
    p_status.add_argument("--no-sync", action="store_true")
    p_status.add_argument("--json", action="store_true")

    p_run_next_trial = sub.add_parser("run-next-trial")
    p_run_next_trial.add_argument("--competition", required=True)
    p_run_next_trial.add_argument("--trial", default=None)
    p_run_next_trial.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_run_next_trial.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p_run_next_trial.add_argument("--allow-api", action="store_true")
    p_run_next_trial.add_argument("--run-now", action="store_true")
    p_run_next_trial.add_argument("--trial-llm-calls", type=int, default=None)
    p_run_next_trial.add_argument("--strategy-calls-today", type=int, default=None)
    p_run_next_trial.add_argument("--low-cost-user-summary", action="store_true")
    p_run_next_trial.add_argument("--dry-run", action="store_true")
    p_run_next_trial.add_argument("--force", action="store_true")
    p_run_next_trial.add_argument("--no-sync", action="store_true")
    p_run_next_trial.add_argument("--db-path", default=None)

    p_auto = sub.add_parser("run-auto-loop")
    p_auto.add_argument("--competition", required=True)
    p_auto.add_argument("--start-trial", default="trial_001")
    p_auto.add_argument("--max-trials", type=int, default=3)
    p_auto.add_argument("--submit-policy", choices=["never", "prepare_only"], default="never")
    p_auto.add_argument("--stop-no-improvement", type=int, default=3)
    p_auto.add_argument("--run-now", action="store_true")
    p_auto.add_argument("--run-command", dest="run_command", default=None)
    p_auto.add_argument("--next-run-command", dest="next_run_command", default=None)

    p_diag = sub.add_parser("diagnose")
    p_diag.add_argument("--competition", required=True)
    p_diag.add_argument("--trial", required=True)

    p_research_protocol = sub.add_parser("research-protocol")
    p_research_protocol.add_argument("--competition", required=True)
    p_research_protocol.add_argument("--trial", required=True)
    p_research_protocol.add_argument("--next-trial", default=None)

    p_review = sub.add_parser("request-review")
    p_review.add_argument("--competition", required=True)
    p_review.add_argument("--trial", required=True)

    p_llm = sub.add_parser("decide-llm")
    p_llm.add_argument("--competition", required=True)
    p_llm.add_argument("--trial", default=None)
    p_llm.add_argument("--reason", required=True)
    p_llm.add_argument("--trial-llm-calls", type=int, default=None)
    p_llm.add_argument("--strategy-calls-today", type=int, default=None)
    p_llm.add_argument("--prompt-summary-path", default=None)

    p_feedback = sub.add_parser("record-feedback")
    p_feedback.add_argument("--competition", required=True)
    p_feedback.add_argument("--trial", required=True)
    p_feedback.add_argument("--topic", required=True)
    p_feedback.add_argument("--question", required=True)
    p_feedback.add_argument("--feedback", required=True)
    p_feedback.add_argument("--decision", required=True)
    p_feedback.add_argument("--follow-up-action", required=True)

    p_submit = sub.add_parser("record-submission")
    p_submit.add_argument("--competition", required=True)
    p_submit.add_argument("--trial", required=True)
    p_submit.add_argument("--version-name", required=True)
    p_submit.add_argument("--submission-file", required=True)
    p_submit.add_argument("--cv-score", type=float, default=None)
    p_submit.add_argument("--previous-lb-score", type=float, default=None)
    p_submit.add_argument("--previous-rank", type=int, default=None)
    p_submit.add_argument("--submitted-lb-score", type=float, default=None)
    p_submit.add_argument("--submitted-rank", type=int, default=None)
    p_submit.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    p_submit.add_argument("--notes", default="")

    p_prepare_submit = sub.add_parser("prepare-submission")
    p_prepare_submit.add_argument("--competition", required=True)
    p_prepare_submit.add_argument("--trial", required=True)
    p_prepare_submit.add_argument("--version-name", required=True)
    p_prepare_submit.add_argument("--submission-file", required=True)
    p_prepare_submit.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    p_prepare_submit.add_argument("--notes", default="")

    p_submit_trial = sub.add_parser("submit-trial")
    p_submit_trial.add_argument("--competition", required=True)
    p_submit_trial.add_argument("--trial", required=True)
    p_submit_trial.add_argument("--version-name", required=True)
    p_submit_trial.add_argument("--submission-file", required=True)
    p_submit_trial.add_argument("--before-score", type=float, default=None)
    p_submit_trial.add_argument("--before-rank", type=int, default=None)
    p_submit_trial.add_argument("--after-score", type=float, default=None)
    p_submit_trial.add_argument("--after-rank", type=int, default=None)
    p_submit_trial.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    p_submit_trial.add_argument("--before-command", dest="before_command", default=None)
    p_submit_trial.add_argument("--submit-command", dest="submit_command", default=None)
    p_submit_trial.add_argument("--after-command", dest="after_command", default=None)
    p_submit_trial.add_argument("--kaggle-competition-slug", dest="kaggle_competition_slug", default=None)
    p_submit_trial.add_argument("--kaggle-team-name", dest="kaggle_team_name", default=None)
    p_submit_trial.add_argument("--kaggle-message", dest="kaggle_message", default=None)
    p_submit_trial.add_argument("--dacon-competition-id", dest="dacon_competition_id", default=None)
    p_submit_trial.add_argument("--dacon-team-name", dest="dacon_team_name", default=None)
    p_submit_trial.add_argument("--dacon-message", dest="dacon_message", default=None)
    p_submit_trial.add_argument("--poll-leaderboard", action="store_true")
    p_submit_trial.add_argument("--poll-attempts", type=int, default=5)
    p_submit_trial.add_argument("--poll-interval-seconds", type=float, default=30.0)
    p_submit_trial.add_argument("--notes", default="")

    p_next = sub.add_parser("plan-next")
    p_next.add_argument("--competition", required=True)
    p_next.add_argument("--source-trial", required=True)
    p_next.add_argument("--next-trial", required=True)

    p_improve = sub.add_parser("plan-improvement")
    p_improve.add_argument("--competition", required=True)
    p_improve.add_argument("--trial", required=True)

    p_advise_models = sub.add_parser("advise-models")
    p_advise_models.add_argument("--competition", required=True)
    p_advise_models.add_argument("--trial", required=True)

    p_patch = sub.add_parser("prepare-patch")
    p_patch.add_argument("--competition", required=True)
    p_patch.add_argument("--source-trial", required=True)
    p_patch.add_argument("--next-trial", required=True)

    p_validate_patch = sub.add_parser("validate-patch")
    p_validate_patch.add_argument("--competition", required=True)
    p_validate_patch.add_argument("--trial", required=True)
    p_validate_patch.add_argument("--user-approved", action="store_true")

    p_apply = sub.add_parser("apply-patch")
    p_apply.add_argument("--competition", required=True)
    p_apply.add_argument("--trial", required=True)
    p_apply.add_argument("--run-command", dest="run_command", default=None)

    p_handoff = sub.add_parser("prepare-handoff")
    p_handoff.add_argument("--competition", required=True)
    p_handoff.add_argument("--trial", required=True)
    p_handoff.add_argument("--user-approved", action="store_true")

    p_write_code_dry_run = sub.add_parser("write-code-dry-run")
    p_write_code_dry_run.add_argument("--competition", required=True)
    p_write_code_dry_run.add_argument("--trial", required=True)

    p_validate_coding_result = sub.add_parser("validate-coding-result")
    p_validate_coding_result.add_argument("--competition", required=True)
    p_validate_coding_result.add_argument("--trial", required=True)

    p_run_code_writer = sub.add_parser("run-code-writer")
    p_run_code_writer.add_argument("--competition", required=True)
    p_run_code_writer.add_argument("--trial", required=True)
    p_run_code_writer.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_run_code_writer.add_argument("--allow-api", action="store_true")
    p_run_code_writer.add_argument("--trial-llm-calls", type=int, default=None)
    p_run_code_writer.add_argument("--strategy-calls-today", type=int, default=None)
    p_run_code_writer.add_argument("--mock-response-file", default=None)
    p_run_code_writer.add_argument("--run-validation-commands", action="store_true")

    p_run_validation_commands = sub.add_parser("run-validation-commands")
    p_run_validation_commands.add_argument("--competition", required=True)
    p_run_validation_commands.add_argument("--trial", required=True)

    p_run_after_validation = sub.add_parser("run-after-validation")
    p_run_after_validation.add_argument("--competition", required=True)
    p_run_after_validation.add_argument("--trial", required=True)
    p_run_after_validation.add_argument("--backend", choices=["local", "colab"], default="local")
    p_run_after_validation.add_argument("--run-now", action="store_true")
    p_run_after_validation.add_argument("--run-command", dest="run_command", default=None)

    p_safe_chain = sub.add_parser("run-safe-execution-chain")
    p_safe_chain.add_argument("--competition", required=True)
    p_safe_chain.add_argument("--trial", required=True)
    p_safe_chain.add_argument("--model", default=DEFAULT_HIGH_COST_MODEL)
    p_safe_chain.add_argument("--allow-api", action="store_true")
    p_safe_chain.add_argument("--trial-llm-calls", type=int, default=None)
    p_safe_chain.add_argument("--strategy-calls-today", type=int, default=None)
    p_safe_chain.add_argument("--mock-response-file", default=None)
    p_safe_chain.add_argument("--backend", choices=["local", "colab"], default="local")
    p_safe_chain.add_argument("--run-now", action="store_true")
    p_safe_chain.add_argument("--run-command", dest="run_command", default=None)

    args = parser.parse_args(argv)

    if args.command == "init":
        init_project(args.competition, args.metric, args.objective)
        print(f"Initialized competition: {args.competition}")
        return 0

    if args.command == "inspect-competition":
        result = inspect_competition(args.competition)
        print(f"Inspected competition: {result['competition_slug']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "start-competition":
        result = start_competition(args.competition, metric=args.metric, objective=args.objective, trial_id=args.trial)
        print(f"Started competition: {result['competition_slug']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "prepare-workspace":
        result = prepare_workspace(
            args.competition,
            source_path=args.source_path,
            topic=args.topic,
            platform=args.platform,
            metric=args.metric,
            objective=args.objective,
            python_path=args.python_path,
            create_workspace=args.create_workspace,
            workspace_root=args.workspace_root,
            target_column=args.target_column,
            id_column=args.id_column,
            required_data_files=args.required_data_file,
            execution_model=args.execution_model,
        )
        print(f"Workspace preparation: {result['competition']} status={result['status']}")
        return 1 if result["status"] == "blocked" else 0

    if args.command == "profile-data":
        result = profile_competition_data(args.competition)
        print(f"Data profile: {result['competition']} status={result['status']} task_type={result['task_type']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "generate-baseline":
        result = generate_baseline_pipeline(args.competition, args.trial)
        print(f"Baseline pipeline: {result['competition']} {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "plan":
        plan = propose_plan(args.competition, args.trial)
        print(f"Created plan for {plan['trial_id']}")
        return 0

    if args.command == "create-job":
        job = create_job(args.competition, args.trial, args.run_command, backend=args.backend)
        print(f"Created job: {job['job_id']}")
        return 0

    if args.command == "run-local":
        job = run_local_job(args.competition, args.trial, args.run_command)
        print(f"Local job {job['status']}: {job['job_id']}")
        return 0

    if args.command == "evaluate":
        report = evaluate_trial(args.competition, args.trial)
        print(f"Recommendation: {report['recommendation']}")
        return 0

    if args.command == "remember":
        row = remember_trial(args.competition, args.trial)
        print(f"Remembered {row['trial_id']} best={row['is_best']}")
        return 0

    if args.command == "validate-config":
        config = simple_yaml.load(trial_dir(args.competition, args.trial) / "config.yaml", default={})
        allowed_path = competition_configs_dir(args.competition) / "allowed_space.yaml"
        if not allowed_path.exists():
            allowed_path = configs_dir() / "allowed_space.yaml"
        allowed = simple_yaml.load(allowed_path, default={})
        errors = validate_config(config, allowed)
        if errors:
            print("\n".join(errors))
            return 1
        print("Config is valid")
        return 0

    if args.command == "validate-execution-profile":
        result = validate_execution_profile(args.competition)
        print(f"Execution profile: {result['competition']} status={result['status']}")
        if result["issues"]:
            print("\n".join(result["issues"]))
        return 0 if result["status"] == "ready" else 1

    if args.command == "validate-aws-paths":
        result = validate_aws_path_readiness(args.competition)
        print(f"AWS path readiness: {result['competition']} status={result['status']}")
        if result["issues"]:
            print("\n".join(result["issues"]))
        return 0 if result["status"] == "ready" else 1

    if args.command == "run-workspace-pipeline":
        result = run_workspace_pipeline(args.competition, args.trial, run_now=args.run_now)
        print(_render_workspace_pipeline_summary(result))
        return 0 if result["status"] in {"planned", "completed"} else 1

    if args.command == "collect-workspace-metrics":
        result = collect_workspace_metrics(args.competition, args.trial)
        print(_render_workspace_metrics_summary(result))
        return 0 if result["status"] == "collected" else 1

    if args.command == "process-workspace-result":
        result = process_workspace_result(args.competition, args.trial)
        print(_render_workspace_result_summary(result))
        return 1 if result["status"] == "blocked" else 0

    if args.command == "plan-next-workspace-trial":
        result = plan_next_workspace_trial(args.competition, args.source_trial, args.next_trial)
        print(
            "Workspace next gate: "
            f"{result['competition']} {result['source_trial_id']} -> {result['next_trial_id']} "
            f"status={result['status']}"
        )
        return 1 if result["status"].startswith("blocked") else 0

    if args.command == "prepare-workspace-handoff":
        result = prepare_workspace_coding_handoff(args.competition, args.trial)
        print(f"Workspace handoff: {result['competition']} {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "run-workspace-code-writer":
        client = FileResponseClient(args.mock_response_file) if args.mock_response_file else None
        result = run_workspace_code_writer(
            args.competition,
            args.trial,
            client=client,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
        )
        print(_render_workspace_code_writer_summary(result))
        return 0 if result["status"] == "accepted" else 1

    if args.command == "validate-workspace-coding-result":
        result = validate_workspace_coding_result(args.competition, args.trial)
        print(_render_workspace_code_validation_summary(result))
        return 0 if result["status"] == "accepted" else 1

    if args.command == "run-workspace-after-coding":
        result = run_workspace_after_coding(args.competition, args.trial, run_now=args.run_now)
        print(_render_workspace_after_coding_summary(result))
        return 0 if result["status"] in {"ready_to_run", "completed"} else 1

    if args.command == "organize-trial-artifacts":
        result = organize_trial_artifacts(
            args.competition,
            args.trial,
            low_cost_user_summary=args.low_cost_user_summary,
            allow_api=args.allow_api,
        )
        print(
            "Trial artifacts organized: "
            f"{result['competition']} {result['trial_id']} status={result['status']} "
            f"moved_debug_files={len(result.get('moved_debug_files', []))}"
        )
        return 0

    if args.command == "demo-one-cycle":
        result = run_demo_one_cycle(
            args.competition,
            args.trial,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            mock_plan_file=args.mock_plan_file,
            mock_response_file=args.mock_response_file,
            run_now=args.run_now,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            show_progress=args.show_progress,
            low_cost_user_summary=args.low_cost_user_summary,
        )
        print(render_demo_cycle_cli_summary(result))
        return 0 if result["status"] in {"planned", "completed"} else 1

    if args.command == "watch-demo-cycle":
        status = watch_demo_agent(
            args.competition,
            args.trial,
            follow=args.follow,
            interval_seconds=args.interval_seconds,
        )
        return 0 if status.get("status") not in {"blocked", "failed", "invalid"} else 1

    if args.command == "demo-graph-cycle":
        result = run_demo_graph_cycle(
            args.competition,
            args.trial,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            mock_plan_file=args.mock_plan_file,
            mock_response_file=args.mock_response_file,
            run_now=args.run_now,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            low_cost_user_summary=args.low_cost_user_summary,
        )
        print(render_demo_cycle_cli_summary(result))
        return 0 if result["status"] in {"planned", "completed"} else 1

    if args.command == "demo-graph-auto-loop":
        result = run_demo_graph_auto_loop(
            args.competition,
            start_trial_id=args.start_trial,
            max_trials=args.max_trials,
            stop_no_improvement=args.stop_no_improvement,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            mock_plan_file=args.mock_plan_file,
            mock_response_file=args.mock_response_file,
            run_now=args.run_now,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            low_cost_user_summary=args.low_cost_user_summary,
        )
        print(
            f"Demo graph auto loop: {result['competition']} "
            f"status={result['status']} trials={len(result['trials'])}"
        )
        best = result.get("best_trial") or {}
        if best:
            print(f"Best trial: {best.get('trial_id')} score={best.get('local_score')}")
        return 0 if result["status"] in {"completed", "stopped_no_improvement"} else 1

    if args.command == "demo-guide":
        return run_demo_guide()

    if args.command == "cycle":
        result = run_cycle(
            args.competition,
            args.trial,
            create_job_request=not args.no_job,
            backend=args.backend,
            run_now=args.run_now,
            command=args.run_command,
            next_trial_id=args.next_trial,
            prepare_next_patch=args.prepare_next_patch,
            apply_next_patch=args.apply_next_patch,
            next_run_command=args.next_run_command,
            run_safe_chain=args.run_safe_chain,
            safe_chain_mock_response_file=args.mock_response_file,
            safe_chain_allow_api=args.safe_chain_allow_api,
            safe_chain_model=args.safe_chain_model,
        )
        print(" -> ".join(result["steps"]))
        if result.get("config_errors"):
            print("\n".join(result["config_errors"]))
            return 1
        return 0

    if args.command == "run-graph-cycle":
        result = run_graph_cycle(
            args.competition,
            args.trial,
            create_job_request=not args.no_job,
            backend=args.backend,
            run_now=args.run_now,
            command=args.run_command,
            next_trial_id=args.next_trial,
            prepare_next_patch=args.prepare_next_patch,
            apply_next_patch=args.apply_next_patch,
            next_run_command=args.next_run_command,
            run_safe_chain=args.run_safe_chain,
            safe_chain_mock_response_file=args.mock_response_file,
            safe_chain_allow_api=args.safe_chain_allow_api,
            safe_chain_model=args.safe_chain_model,
        )
        print(" -> ".join(result["steps"]))
        if result.get("config_errors"):
            print("\n".join(result["config_errors"]))
            return 1
        return 0

    if args.command == "build-retrieval-index":
        result = build_document_index(args.competition)
        print(f"Retrieval index: {args.competition} documents={result['document_count']}")
        print(result["index_file"])
        return 0

    if args.command == "retrieve-documents":
        result = retrieve_documents(args.competition, args.query, limit=args.limit)
        print(f"Retrieved documents: {result['competition']} results={result['result_count']}")
        for item in result["results"]:
            print(f"- score={item['score']} kind={item['source_kind']} path={item['source_path']}")
        return 0

    if args.command == "sync-state-db":
        db_path = Path(args.db_path) if args.db_path else None
        result = sync_state_db(args.competition, db_path=db_path)
        print(
            "State DB sync: "
            f"status={result['status']} "
            f"competitions={result['competition_count']} "
            f"trials={result['trial_count']} "
            f"artifacts={result['artifact_count']} "
            f"token_usage={result['token_usage_count']} "
            f"submissions={result['submission_count']} "
            f"rebuilt_rows={result.get('removed_stale_rows', 0)}"
        )
        print(result["db_path"])
        return 0 if result["status"] == "completed" else 1

    if args.command == "check-dacon-submission-limit":
        result = check_dacon_submission_limit(args.competition)
        print(result["message"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "set-dacon-submission-limit":
        value = None if args.clear else args.value
        if not args.clear and value is None:
            print("--value <N> or --clear is required.")
            return 1
        result = set_dacon_submission_limit_override(args.competition, value)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "list-experiments":
        db_path = Path(args.db_path) if args.db_path else None
        if args.sync:
            sync_state_db(db_path=db_path)
        result = list_experiment_statuses(db_path)
        print(to_pretty_json(result) if args.json else render_experiment_statuses(result))
        return 0

    if args.command == "show-experiment":
        db_path = Path(args.db_path) if args.db_path else None
        if args.sync:
            sync_state_db(args.competition, db_path=db_path)
        result = get_experiment_status(args.competition, db_path)
        print(to_pretty_json(result) if args.json else render_experiment_status(result))
        return 0 if result.get("competition") else 1

    if args.command == "show-trial":
        db_path = Path(args.db_path) if args.db_path else None
        if args.sync:
            sync_state_db(args.competition, db_path=db_path)
        result = get_trial_detail(args.competition, args.trial, db_path)
        print(to_pretty_json(result) if args.json else render_trial_detail(result))
        return 0 if result.get("summary") else 1

    if args.command == "status":
        db_path = Path(args.db_path) if args.db_path else None
        if args.sync or not args.no_sync:
            sync_state_db(args.competition, db_path=db_path)
        result = build_operations_status(competition=args.competition, db_path=db_path)
        print(to_pretty_json(result) if args.json else render_operations_status(result))
        if args.competition and not result.get("experiment", {}).get("competition"):
            return 1
        return 0

    if args.command == "run-next-trial":
        db_path = Path(args.db_path) if args.db_path else None
        if not args.no_sync:
            sync_state_db(args.competition, db_path=db_path)
        status = build_operations_status(competition=args.competition, db_path=db_path)
        experiment = status.get("experiment") or {}
        operation = experiment.get("operation") or {}
        trial_id = args.trial or operation.get("next_trial_id") or "trial_001"
        if not experiment.get("competition"):
            print(render_operations_status(status))
            return 1
        if not can_run_next_trial(operation) and not args.force:
            print(render_operations_status(status))
            print("")
            print("중단: 현재 상태에서는 다음 trial을 바로 실행하지 않습니다. 필요하면 --force를 사용하세요.")
            return 1
        if args.dry_run:
            print(render_operations_status(status))
            print("")
            print(f"Dry run: 다음 실행 대상은 {args.competition} / {trial_id} 입니다.")
            return 0
        result = run_demo_graph_cycle(
            args.competition,
            trial_id,
            model=args.model,
            provider=args.provider,
            allow_api=args.allow_api,
            run_now=args.run_now,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            low_cost_user_summary=args.low_cost_user_summary,
        )
        if not args.no_sync:
            sync_state_db(args.competition, db_path=db_path)
        print(
            "Trial cycle: "
            f"{result.get('competition', args.competition)} {result.get('trial_id', trial_id)} "
            f"status={result.get('status')}"
        )
        return 0 if result.get("status") == "completed" else 1

    if args.command == "run-auto-loop":
        result = run_auto_research_loop(
            args.competition,
            start_trial_id=args.start_trial,
            max_trials=args.max_trials,
            submit_policy=args.submit_policy,
            stop_no_improvement=args.stop_no_improvement,
            run_now=args.run_now,
            command=args.run_command,
            next_run_command=args.next_run_command,
        )
        print(f"Auto loop: {result['competition']} status={result['status']} trials={len(result['trials'])}")
        return 0 if result["status"] in {"completed", "stopped_no_improvement"} else 1

    if args.command == "diagnose":
        diagnosis = diagnose_trial(args.competition, args.trial)
        print(f"Diagnosis: needs_user_review={diagnosis['needs_user_review']}")
        return 0

    if args.command == "research-protocol":
        result = build_research_protocol(args.competition, args.trial, args.next_trial)
        print(
            "Research protocol: "
            f"{result['trial_id']} issues={len(result['issues'])} "
            f"strategy={result['recommended_action']['strategy']}"
        )
        return 0

    if args.command == "request-review":
        diagnosis = diagnose_trial(args.competition, args.trial)
        human_review = decide_human_review(args.competition, args.trial, diagnosis)
        if human_review["decision"] == "prepare_review_pack":
            prepare_review_pack(args.competition, args.trial, diagnosis)
        path = request_user_review(args.competition, args.trial, diagnosis)
        print(f"Review request: {path.as_posix()}")
        return 0

    if args.command == "decide-llm":
        decision = log_llm_decision(
            args.competition,
            args.trial,
            args.reason,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            prompt_summary_path=args.prompt_summary_path,
        )
        print(f"LLM decision: {decision['decision']} reason={decision['reason']}")
        return 0

    if args.command == "record-feedback":
        row = record_user_feedback(
            args.competition,
            args.trial,
            topic=args.topic,
            question=args.question,
            user_feedback=args.feedback,
            decision=args.decision,
            follow_up_action=args.follow_up_action,
        )
        print(f"Recorded feedback: {row['decision']}")
        return 0

    if args.command == "record-submission":
        row = record_submission_result(
            competition=args.competition,
            trial_id=args.trial,
            version_name=args.version_name,
            submission_file=args.submission_file,
            cv_score=args.cv_score,
            previous_lb_score=args.previous_lb_score,
            previous_rank=args.previous_rank,
            submitted_lb_score=args.submitted_lb_score,
            submitted_rank=args.submitted_rank,
            objective=args.objective,
            notes=args.notes,
        )
        print(f"Recorded submission: {row['version_name']} best={row['is_best']}")
        return 0

    if args.command == "prepare-submission":
        manifest = prepare_submission(
            competition=args.competition,
            trial_id=args.trial,
            version_name=args.version_name,
            submission_file=args.submission_file,
            objective=args.objective,
            notes=args.notes,
        )
        print(f"Prepared submission: {manifest['trial_id']} status={manifest['status']}")
        return 0 if manifest["status"] == "ready" else 1

    if args.command == "submit-trial":
        result = submit_trial(
            competition=args.competition,
            trial_id=args.trial,
            version_name=args.version_name,
            submission_file=args.submission_file,
            before_score=args.before_score,
            before_rank=args.before_rank,
            after_score=args.after_score,
            after_rank=args.after_rank,
            objective=args.objective,
            before_command=args.before_command,
            submit_command=args.submit_command,
            after_command=args.after_command,
            kaggle_competition_slug=args.kaggle_competition_slug,
            kaggle_team_name=args.kaggle_team_name,
            kaggle_message=args.kaggle_message,
            dacon_competition_id=args.dacon_competition_id,
            dacon_team_name=args.dacon_team_name,
            dacon_message=args.dacon_message,
            poll_leaderboard=args.poll_leaderboard,
            poll_attempts=args.poll_attempts,
            poll_interval_seconds=args.poll_interval_seconds,
            notes=args.notes,
        )
        print(f"Submit trial: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] in {"recorded", "submitted"} else 1

    if args.command == "plan-next":
        plan = propose_next_experiment(args.competition, args.source_trial, args.next_trial)
        print(f"Next experiment: {plan['next_trial_id']} strategy={plan['strategy']}")
        return 0

    if args.command == "plan-improvement":
        plan = plan_pipeline_improvement(args.competition, args.trial)
        print(f"Pipeline improvement: {plan['trial_id']} axis={plan['primary_axis']}")
        return 0

    if args.command == "advise-models":
        result = advise_model_candidates(args.competition, args.trial)
        print(f"Model candidates: {result['trial_id']} scope={result['recommendation_scope']}")
        return 0

    if args.command == "prepare-patch":
        plan = prepare_patch_plan(args.competition, args.source_trial, args.next_trial)
        print(f"Patch plan: {plan['next_trial_id']} strategy={plan['strategy']}")
        return 0

    if args.command == "validate-patch":
        result = validate_patch_plan(args.competition, args.trial, user_approved=args.user_approved)
        print(f"Patch validation: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "apply-patch":
        result = apply_patch_plan(args.competition, args.trial, run_command=args.run_command)
        print(f"Code edit: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] in {"ready", "executed"} else 1

    if args.command == "prepare-handoff":
        result = prepare_coding_handoff(args.competition, args.trial, user_approved=args.user_approved)
        print(f"Coding handoff: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "ready" else 1

    if args.command == "write-code-dry-run":
        result = create_dry_run_coding_result(args.competition, args.trial)
        print(f"Coding dry run: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "completed" else 1

    if args.command == "validate-coding-result":
        result = validate_coding_result(args.competition, args.trial)
        print(f"Coding result validation: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "accepted" else 1

    if args.command == "run-code-writer":
        client = FileResponseClient(args.mock_response_file) if args.mock_response_file else None
        result = run_code_writer(
            args.competition,
            args.trial,
            client=client,
            model=args.model,
            allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            run_validation_after=args.run_validation_commands,
        )
        print(f"Code writer: {result['trial_id']} status={result['status']}")
        validation_status = result.get("validation_command_status")
        return 0 if result["status"] == "accepted" and validation_status in {None, "passed"} else 1

    if args.command == "run-validation-commands":
        result = run_validation_commands(args.competition, args.trial)
        print(f"Validation commands: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] == "passed" else 1

    if args.command == "run-after-validation":
        result = run_after_validation(
            args.competition,
            args.trial,
            command=args.run_command,
            backend=args.backend,
            run_now=args.run_now,
        )
        print(f"Post-validation execution: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] in {"job_created", "executed", "ready_to_evaluate"} else 1

    if args.command == "run-safe-execution-chain":
        client = FileResponseClient(args.mock_response_file) if args.mock_response_file else None
        result = run_safe_execution_chain(
            args.competition,
            args.trial,
            client=client,
            model=args.model,
            allow_api=args.allow_api,
            trial_llm_calls=args.trial_llm_calls,
            strategy_calls_today=args.strategy_calls_today,
            command=args.run_command,
            backend=args.backend,
            run_now=args.run_now,
        )
        print(f"Safe execution chain: {result['trial_id']} status={result['status']}")
        return 0 if result["status"] in {"job_created", "executed", "ready_to_evaluate"} else 1

    return 1


def _configure_utf8_console() -> None:
    """Prefer UTF-8 for Korean CLI output on Windows terminals."""
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _render_workspace_pipeline_summary(result: dict) -> str:
    lines = [
        "Workspace 실행 요약",
        f"- 실험: {result.get('competition')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    command_results = result.get("command_results") or []
    if command_results:
        passed = [
            item.get("stage") or item.get("name") or item.get("command")
            for item in command_results
            if item.get("returncode") == 0 or item.get("status") == "passed"
        ]
        failed = [
            item.get("stage") or item.get("name") or item.get("command")
            for item in command_results
            if not (item.get("returncode") == 0 or item.get("status") == "passed")
        ]
        passed = [str(item) for item in passed if item]
        failed = [str(item) for item in failed if item]
        if passed:
            lines.append(f"- 완료 명령: {', '.join(passed)}")
        if failed:
            lines.append(f"- 확인 필요: {', '.join(failed)}")
    if result.get("next_action"):
        lines.append(f"- 다음 조치: {result.get('next_action')}")
    return "\n".join(lines)


def _render_workspace_metrics_summary(result: dict) -> str:
    lines = [
        "Metrics 수집 요약",
        f"- 실험: {result.get('competition')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    score = result.get("cv_score")
    if score is None:
        score = result.get("local_score")
    metric = result.get("metric")
    if score is not None:
        lines.append(f"- 점수: {metric or 'score'} = {score}")
    if result.get("metrics_path"):
        lines.append(f"- metrics: {result.get('metrics_path')}")
    issues = result.get("issues") or []
    if issues:
        lines.append(f"- 이슈: {', '.join(str(item) for item in issues[:3])}")
    return "\n".join(lines)


def _render_workspace_result_summary(result: dict) -> str:
    lines = [
        "실험 결과 처리 요약",
        f"- 실험: {result.get('competition')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    evaluation = result.get("evaluation") if isinstance(result.get("evaluation"), dict) else {}
    diagnosis = result.get("diagnosis") if isinstance(result.get("diagnosis"), dict) else {}
    if evaluation.get("score") is not None:
        lines.append(f"- 평가 점수: {evaluation.get('score')}")
    if diagnosis.get("strategy_recommendation"):
        lines.append(f"- 전략 판단: {diagnosis.get('strategy_recommendation')}")
    if result.get("next_action"):
        lines.append(f"- 다음 조치: {result.get('next_action')}")
    return "\n".join(lines)


def _render_workspace_code_writer_summary(result: dict) -> str:
    lines = [
        "코드 작성 요약",
        f"- 실험: {result.get('competition', '-')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    changed = result.get("changed_files") or []
    if changed:
        preview = ", ".join(str(item) for item in changed[:3])
        more = f" 외 {len(changed) - 3}개" if len(changed) > 3 else ""
        lines.append(f"- 변경 파일: {len(changed)}개 ({preview}{more})")
    issues = result.get("issues") or result.get("blocking_issues") or []
    if issues:
        lines.append(f"- 이슈: {', '.join(str(item) for item in issues[:3])}")
    if result.get("next_action"):
        lines.append(f"- 다음 조치: {result.get('next_action')}")
    return "\n".join(lines)


def _render_workspace_code_validation_summary(result: dict) -> str:
    lines = [
        "코드 검증 요약",
        f"- 실험: {result.get('competition', '-')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    changed = result.get("changed_files") or []
    if changed:
        lines.append(f"- 검증된 변경 파일: {len(changed)}개")
    issues = result.get("issues") or []
    if issues:
        lines.append(f"- 이슈: {', '.join(str(item) for item in issues[:3])}")
    if result.get("next_action"):
        lines.append(f"- 다음 조치: {result.get('next_action')}")
    return "\n".join(lines)


def _render_workspace_after_coding_summary(result: dict) -> str:
    lines = [
        "코드 반영 후 실행 요약",
        f"- 실험: {result.get('competition', '-')} / {result.get('trial_id')}",
        f"- 상태: {result.get('status')}",
    ]
    if result.get("workspace_run_status"):
        lines.append(f"- 실행 상태: {result.get('workspace_run_status')}")
    if result.get("metrics_status"):
        lines.append(f"- metrics 상태: {result.get('metrics_status')}")
    if result.get("next_action"):
        lines.append(f"- 다음 조치: {result.get('next_action')}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
