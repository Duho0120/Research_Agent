"""Per-user ECS task lifecycle for the multi-tenant gateway.

Launches (or reuses) one isolated Fargate task per logged-in user, so
research_agent/web_app.py itself needs zero multi-tenancy code -- it is the
same single-tenant app the local installer and Docker standalone ship,
just running in a container scoped to one person's EFS path instead of one
person's own computer. See the design discussion this followed: routing
users to their own containers (this module) was chosen over rewriting the
app to be request-scoped, because the latter touches paths.project_root()
call sites throughout the whole codebase.

On-demand launch (ensure_user_task) plus an idle reaper (start_idle_reaper):
a background thread periodically stops any user's task that has both gone
quiet (no proxied request in RESEARCH_AGENT_IDLE_THRESHOLD_SECONDS) and is
not actually mid-experiment (checked live via that task's own /api/status
loop state, never inferred from request timing alone -- a student who
leaves the dashboard tab open while a multi-hour trial runs must not have
it killed out from under them). The next login after a stop just pays the
normal ensure_user_task cold-start cost again, same as this module's
"lost on restart" caches elsewhere.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from typing import Any

import boto3

CLUSTER = os.environ.get("RESEARCH_AGENT_ECS_CLUSTER", "research-agent-cluster")
TASK_DEFINITION = os.environ.get("RESEARCH_AGENT_ECS_TASK_DEFINITION", "research-agent-worker")
CONTAINER_NAME = os.environ.get("RESEARCH_AGENT_ECS_CONTAINER_NAME", "research-agent")
# Deliberately not AWS_REGION: App Runner (where this gateway itself runs)
# injects that var pointing at its OWN region (ap-northeast-1), which
# silently overrode this module's ap-northeast-2 default and sent every
# ECS call to the wrong region (ClusterNotFoundException, found live).
# The ECS cluster/EFS/task infra intentionally lives in ap-northeast-2
# regardless of which region hosts the gateway itself.
REGION = os.environ.get("RESEARCH_AGENT_ECS_REGION", "ap-northeast-2")
APP_PORT = int(os.environ.get("RESEARCH_AGENT_APP_PORT", "8080"))
GATEWAY_SHARED_SECRET = os.environ.get("RESEARCH_AGENT_GATEWAY_SHARED_SECRET", "")

# research-agent-<user-id>/<suffix>, matching gateway/app.py's SECRET_FIELDS
# naming convention for that same user's Secrets Manager entries.
_SECRET_SUFFIXES = [
    ("OPENAI_API_KEY", "openai"),
    ("KAGGLE_USERNAME", "kaggle-username"),
    ("KAGGLE_KEY", "kaggle-key"),
    ("DACON_PERSONAL_TOKEN", "dacon"),
]

USER_TASK_TAG_KEY = "research-agent-user"


class TaskLaunchError(RuntimeError):
    pass


def _subnets() -> list[str]:
    return [value for value in os.environ.get("RESEARCH_AGENT_ECS_SUBNETS", "").split(",") if value]


def _security_groups() -> list[str]:
    return [value for value in os.environ.get("RESEARCH_AGENT_ECS_SECURITY_GROUPS", "").split(",") if value]


# sub -> {"task_arn", "endpoint", "started_at"}. In-memory only, same
# "lost on restart, acceptable for now" tradeoff as gateway/app.py's
# SESSIONS dict -- a lost entry just means the next request pays the cost
# of _find_running_task_for_user re-discovering it (or relaunching, if it
# genuinely is not running anymore) instead of hitting the cache.
_USER_TASKS: dict[str, dict[str, Any]] = {}

_ecs_client = None
_ec2_client = None


def _ecs():
    global _ecs_client
    if _ecs_client is None:
        _ecs_client = boto3.client("ecs", region_name=REGION)
    return _ecs_client


def _ec2():
    global _ec2_client
    if _ec2_client is None:
        _ec2_client = boto3.client("ec2", region_name=REGION)
    return _ec2_client


_secretsmanager_client = None


def _secretsmanager():
    global _secretsmanager_client
    if _secretsmanager_client is None:
        _secretsmanager_client = boto3.client("secretsmanager", region_name=REGION)
    return _secretsmanager_client


def _secret_name(sub: str, suffix: str) -> str:
    return f"research-agent/{sub}/{suffix}"


def _secret_full_arn(sub: str, suffix: str) -> str:
    """ECS's `secrets.valueFrom` needs the *complete* ARN, including the
    random 6-character suffix Secrets Manager appends on creation --
    discovered live: passing just the name (or an ARN missing that suffix)
    makes ECS fall back to batch-fetching via ssm:GetParameters instead of
    secretsmanager:GetSecretValue, which the execution role was never
    granted and fails with AccessDeniedException.
    """
    name = _secret_name(sub, suffix)
    try:
        return _secretsmanager().describe_secret(SecretId=name)["ARN"]
    except Exception as exc:  # noqa: BLE001 - surfaced as a launch failure, not a crash
        raise TaskLaunchError(f"Secret not found for this user ({name}): {exc}") from exc


def ensure_user_task(sub: str, email: str) -> dict[str, Any]:
    """Returns {"task_arn", "endpoint", "started_at", "last_seen_at"} for
    the user's task, launching one if none is already running. Raises
    TaskLaunchError on failure (caller renders this as an error page, see
    app.py). Every call -- cache hit or fresh launch -- refreshes
    last_seen_at, which is what the idle reaper (below) measures against.
    """
    cached = _USER_TASKS.get(sub)
    if cached and _task_is_running(cached["task_arn"]):
        cached["last_seen_at"] = time.time()
        return cached

    existing = _find_running_task_for_user(sub)
    if existing:
        existing["last_seen_at"] = time.time()
        _USER_TASKS[sub] = existing
        return existing

    launched = _launch_task(sub, email)
    launched["last_seen_at"] = time.time()
    _USER_TASKS[sub] = launched
    return launched


def _task_is_running(task_arn: str) -> bool:
    try:
        response = _ecs().describe_tasks(cluster=CLUSTER, tasks=[task_arn])
    except Exception:  # noqa: BLE001 - treat any API trouble as "not confirmed running"
        return False
    tasks = response.get("tasks") or []
    return bool(tasks) and tasks[0].get("lastStatus") == "RUNNING"


def _find_running_task_for_user(sub: str) -> dict[str, Any] | None:
    task_arns = (_ecs().list_tasks(cluster=CLUSTER, desiredStatus="RUNNING").get("taskArns")) or []
    if not task_arns:
        return None
    response = _ecs().describe_tasks(cluster=CLUSTER, tasks=task_arns, include=["TAGS"])
    for task in response.get("tasks") or []:
        tags = {tag["key"]: tag["value"] for tag in task.get("tags") or []}
        if tags.get(USER_TASK_TAG_KEY) != sub or task.get("lastStatus") != "RUNNING":
            continue
        endpoint = _endpoint_from_task(task)
        if endpoint:
            return {"task_arn": task["taskArn"], "endpoint": endpoint, "started_at": time.time()}
    return None


_registered_task_definitions: set[str] = set()


def _user_task_definition_family(sub: str) -> str:
    # ECS family names are restricted to [a-zA-Z0-9_-]; Cognito subs are
    # UUIDs so this is a no-op today, but sanitize rather than assume.
    safe_sub = re.sub(r"[^a-zA-Z0-9_-]", "-", sub)
    return f"{TASK_DEFINITION}-{safe_sub}"


def _ensure_user_task_definition(sub: str) -> str:
    """ECS run_task's overrides support environment but not secrets (no
    per-launch secret injection in the API) -- discovered live while
    testing this. So each user gets their own tiny task definition
    (registering one is free and instant) that is identical to the base
    research-agent-worker definition except its secrets block points at
    that user's own Secrets Manager entries. Everything else (STORAGE_DIR,
    the user label, ...) still comes from the regular run_task overrides.
    """
    family = _user_task_definition_family(sub)
    if family in _registered_task_definitions:
        return family
    try:
        _ecs().describe_task_definition(taskDefinition=family)
        _registered_task_definitions.add(family)
        return family
    except Exception:  # noqa: BLE001 - not registered yet; fall through and register it
        pass

    base = _ecs().describe_task_definition(taskDefinition=TASK_DEFINITION)["taskDefinition"]
    container = dict(base["containerDefinitions"][0])
    container["secrets"] = [
        {"name": env_var, "valueFrom": _secret_full_arn(sub, suffix)} for env_var, suffix in _SECRET_SUFFIXES
    ]
    _ecs().register_task_definition(
        family=family,
        networkMode=base["networkMode"],
        requiresCompatibilities=base["requiresCompatibilities"],
        cpu=base["cpu"],
        memory=base["memory"],
        executionRoleArn=base["executionRoleArn"],
        containerDefinitions=[container],
        volumes=base.get("volumes", []),
    )
    _registered_task_definitions.add(family)
    return family


def _launch_task(sub: str, email: str) -> dict[str, Any]:
    subnets = _subnets()
    security_groups = _security_groups()
    if not subnets or not security_groups:
        raise TaskLaunchError(
            "RESEARCH_AGENT_ECS_SUBNETS / RESEARCH_AGENT_ECS_SECURITY_GROUPS is not configured."
        )
    task_definition_family = _ensure_user_task_definition(sub)
    try:
        response = _ecs().run_task(
            cluster=CLUSTER,
            taskDefinition=task_definition_family,
            launchType="FARGATE",
            count=1,
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": subnets,
                    "securityGroups": security_groups,
                    # No NAT Gateway in this design (see deploy/aws/README.ko.md) --
                    # the task needs its own outbound internet access (OpenAI/Kaggle/
                    # DACON calls), so it gets a public IP directly.
                    "assignPublicIp": "ENABLED",
                }
            },
            tags=[{"key": USER_TASK_TAG_KEY, "value": sub}],
            overrides={
                "containerOverrides": [
                    {
                        "name": CONTAINER_NAME,
                        "environment": [
                            {"name": "RESEARCH_AGENT_STORAGE_DIR", "value": f"/mnt/research-agent/users/{sub}"},
                            {
                                "name": "RESEARCH_AGENT_RUNTIME_DIR",
                                "value": f"/mnt/research-agent/users/{sub}/runtime",
                            },
                            {"name": "RESEARCH_AGENT_USER_LABEL", "value": email},
                            {"name": "RESEARCH_AGENT_GATEWAY_SHARED_SECRET", "value": GATEWAY_SHARED_SECRET},
                            {"name": "PORT", "value": str(APP_PORT)},
                        ],
                    }
                ]
            },
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as a launch failure
        raise TaskLaunchError(str(exc)) from exc

    failures = response.get("failures") or []
    if failures:
        raise TaskLaunchError(f"ECS rejected the task: {failures}")
    task_arn = response["tasks"][0]["taskArn"]
    endpoint = _wait_for_task_endpoint(task_arn)
    return {"task_arn": task_arn, "endpoint": endpoint, "started_at": time.time()}


def _wait_for_task_endpoint(task_arn: str, *, timeout_seconds: float = 90.0, poll_seconds: float = 3.0) -> str:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        response = _ecs().describe_tasks(cluster=CLUSTER, tasks=[task_arn])
        tasks = response.get("tasks") or []
        if tasks:
            task = tasks[0]
            status = task.get("lastStatus")
            if status == "RUNNING":
                endpoint = _endpoint_from_task(task)
                if endpoint:
                    return endpoint
            if status == "STOPPED":
                raise TaskLaunchError(f"Task stopped before becoming ready: {task.get('stoppedReason')}")
        time.sleep(poll_seconds)
    raise TaskLaunchError("Timed out waiting for the task to become ready.")


def _endpoint_from_task(task: dict[str, Any]) -> str | None:
    for attachment in task.get("attachments") or []:
        if attachment.get("type") != "ElasticNetworkInterface":
            continue
        details = {item["name"]: item.get("value") for item in attachment.get("details") or []}
        network_interface_id = details.get("networkInterfaceId")
        if not network_interface_id:
            continue
        public_ip = _public_ip_for_eni(network_interface_id)
        if public_ip:
            return f"http://{public_ip}:{APP_PORT}"
    return None


def _public_ip_for_eni(network_interface_id: str) -> str | None:
    try:
        response = _ec2().describe_network_interfaces(NetworkInterfaceIds=[network_interface_id])
    except Exception:  # noqa: BLE001 - the ENI may not be fully attached yet; caller keeps polling
        return None
    interfaces = response.get("NetworkInterfaces") or []
    if not interfaces:
        return None
    association = interfaces[0].get("Association") or {}
    return association.get("PublicIp")


# ---------------------------------------------------------------------------
# Idle reaper: stops a user's task once it has been quiet for a while AND is
# not actually mid-experiment. See the module docstring for why both
# conditions matter -- request-timing alone can't tell a student who is
# just reading the dashboard from one whose trial is genuinely still running.

IDLE_THRESHOLD_SECONDS = int(os.environ.get("RESEARCH_AGENT_IDLE_THRESHOLD_SECONDS", str(20 * 60)))
_REAP_INTERVAL_SECONDS = int(os.environ.get("RESEARCH_AGENT_REAP_INTERVAL_SECONDS", "300"))
_BUSY_LOOP_STATUSES = {"running", "starting", "resuming"}

_reaper_thread: threading.Thread | None = None
_reaper_stop = threading.Event()


def start_idle_reaper() -> None:
    """Idempotent: safe to call every time the gateway starts up."""
    global _reaper_thread
    if _reaper_thread is not None:
        return
    _reaper_thread = threading.Thread(target=_reap_loop, name="research-agent-idle-reaper", daemon=True)
    _reaper_thread.start()


def _reap_loop() -> None:
    while not _reaper_stop.wait(_REAP_INTERVAL_SECONDS):
        _reap_once()


def _reap_once() -> None:
    now = time.time()
    for sub, task in list(_USER_TASKS.items()):
        idle_seconds = now - task.get("last_seen_at", task.get("started_at", now))
        if idle_seconds < IDLE_THRESHOLD_SECONDS:
            continue
        if _task_is_busy(task["endpoint"]):
            continue
        try:
            _ecs().stop_task(cluster=CLUSTER, task=task["task_arn"], reason="idle timeout")
        except Exception:  # noqa: BLE001 - try again next sweep rather than crash the reaper thread
            continue
        _USER_TASKS.pop(sub, None)


def _task_is_busy(endpoint: str) -> bool:
    """Asks the task itself whether an experiment loop is actually running
    (via the same /api/status the dashboard polls), rather than guessing
    from request timing. Any failure to ask is treated as "busy" -- a
    network blip must never be the reason a mid-experiment task gets
    stopped, only a confirmed idle status may.
    """
    request = urllib.request.Request(
        f"{endpoint}/api/status",
        headers={"X-Gateway-Auth": GATEWAY_SHARED_SECRET, "User-Agent": "ResearchAgentReaper/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - deliberately broad: any failure to confirm idle must default to "busy"
        return True
    loop = ((payload.get("snapshot") or {}).get("loop") or {})
    return str(loop.get("status") or "") in _BUSY_LOOP_STATUSES
