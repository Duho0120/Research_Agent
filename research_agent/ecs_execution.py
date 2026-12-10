"""Launch a registered experiment as a bounded ECS Fargate task.

The web process only supplies the authenticated user and requested trial
count. The command itself comes from ``container_execution.yaml`` so browser
input can never become an arbitrary container command.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .container_execution import render_ecs_container_override


class EcsExecutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class EcsExecutionSettings:
    cluster: str
    task_definition: str
    region: str
    subnets: list[str]
    security_groups: list[str]
    assign_public_ip: str


def ecs_execution_enabled() -> bool:
    return os.environ.get("RESEARCH_AGENT_ECS_EXECUTION_ENABLED", "").strip().casefold() in {
        "1", "true", "yes", "on"
    }


def ecs_execution_settings() -> EcsExecutionSettings:
    def required(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise EcsExecutionError(f"AWS ECS 실행 설정이 비어 있습니다: {name}")
        return value

    subnets = _csv(required("RESEARCH_AGENT_ECS_SUBNETS"))
    security_groups = _csv(required("RESEARCH_AGENT_ECS_SECURITY_GROUPS"))
    if not subnets or not security_groups:
        raise EcsExecutionError("AWS ECS 서브넷과 보안 그룹을 하나 이상 설정해주세요.")
    assign_public_ip = os.environ.get("RESEARCH_AGENT_ECS_ASSIGN_PUBLIC_IP", "ENABLED").strip().upper()
    if assign_public_ip not in {"ENABLED", "DISABLED"}:
        raise EcsExecutionError("RESEARCH_AGENT_ECS_ASSIGN_PUBLIC_IP는 ENABLED 또는 DISABLED여야 합니다.")
    return EcsExecutionSettings(
        cluster=required("RESEARCH_AGENT_ECS_CLUSTER"),
        task_definition=required("RESEARCH_AGENT_ECS_WORKER_TASK_DEFINITION"),
        region=os.environ.get("AWS_REGION", "ap-northeast-2").strip() or "ap-northeast-2",
        subnets=subnets,
        security_groups=security_groups,
        assign_public_ip=assign_public_ip,
    )


def launch_ecs_experiment(
    competition: str,
    *,
    user_id: int,
    trial_id: str,
    trial_count: int,
    ecs_client: Any | None = None,
    client_token: str | None = None,
) -> dict[str, str]:
    if not ecs_execution_enabled():
        raise EcsExecutionError("AWS ECS 실행 기능이 아직 활성화되지 않았습니다.")
    settings = ecs_execution_settings()
    overrides = render_ecs_container_override(
        competition,
        user_id=user_id,
        trial_id=trial_id,
        trial_count=trial_count,
    )
    if ecs_client is None:
        try:
            import boto3
        except ImportError as error:  # pragma: no cover - image dependency guard
            raise EcsExecutionError("boto3가 설치되지 않아 AWS ECS를 호출할 수 없습니다.") from error
        ecs_client = boto3.client("ecs", region_name=settings.region)

    response = ecs_client.run_task(
        cluster=settings.cluster,
        taskDefinition=settings.task_definition,
        launchType="FARGATE",
        networkConfiguration={
            "awsvpcConfiguration": {
                "subnets": settings.subnets,
                "securityGroups": settings.security_groups,
                "assignPublicIp": settings.assign_public_ip,
            }
        },
        overrides=overrides,
        startedBy=f"research-agent-user-{user_id}",
        **({"clientToken": client_token} if client_token else {}),
    )
    failures = response.get("failures") or []
    tasks = response.get("tasks") or []
    if failures or not tasks:
        reason = ", ".join(str(item.get("reason") or item.get("arn") or "unknown") for item in failures)
        raise EcsExecutionError(f"ECS 작업을 시작하지 못했습니다: {reason or '작업 정보가 없습니다.'}")
    task_arn = str(tasks[0].get("taskArn") or "")
    if not task_arn:
        raise EcsExecutionError("ECS 작업을 시작했지만 작업 ARN을 받지 못했습니다.")
    return {"task_arn": task_arn, "task_id": task_arn.rsplit("/", 1)[-1]}


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]
