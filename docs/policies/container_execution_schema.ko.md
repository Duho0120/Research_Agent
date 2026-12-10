# Container Execution Schema

`container_execution.yaml`은 한 실험을 AWS의 독립 작업 컨테이너로 실행하기 위한 계약이다.
실행 시점에 웹 서버가 임의 명령을 조합하지 않도록, 실험 등록 때 생성하고 검증한다.

저장 위치:

```text
competitions/<experiment-id>/container_execution.yaml
```

기본 계약:

```yaml
schema_version: "1.0"
competition: demand-forecast
launcher: ecs_fargate
image_role: research-agent-worker
resources:
  cpu: 2048
  memory: 4096
timeout_seconds: 7200
storage:
  root: /mnt/research-agent
  workspace_relative_path: demo_workspaces/{competition}
  trial_relative_path: experiments/{competition}
  runtime_relative_path: runtime/{competition}
submission_mode: manual
```

원칙:

- 실행 단위는 `실험 1개 + 요청된 trial`이다. 사용자 권한은 웹앱에서 제어한다.
- 작업 파일과 로그는 EFS의 실험별 경로에만 기록한다.
- 최대 실행 시간은 2시간이 기본값이며 4시간을 넘길 수 없다.
- 제출은 자동화하지 않는다. 실제 외부 제출은 이후 별도 승인 흐름에서만 연결한다.
- 이미지와 실행 명령은 플랫폼이 제공하는 worker 계약으로 고정한다. 사용자가 입력한 쉘 명령은 실행하지 않는다.

EFS 기준 경로:

```text
/mnt/research-agent/demo_workspaces/<experiment-id>/  # 코드·데이터·outputs
/mnt/research-agent/experiments/<experiment-id>/      # trial·계획·로그
/mnt/research-agent/runtime/<experiment-id>/          # 실행 lock·상태
```

검증 산출물:

```text
competitions/<experiment-id>/container_execution_validation.json
competitions/<experiment-id>/container_execution_validation.md
```

향후 AWS dispatcher는 `render_ecs_container_override()`가 만든 payload를 사용해 ECS `RunTask`만 호출한다. 이 단계에서는 AWS 호출이나 Docker 실행을 하지 않는다.
