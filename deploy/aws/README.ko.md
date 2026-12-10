# AWS 배포 가이드

> **현재 상태(2026-08-20)**: 메인 배포 경로는 여전히 [설치 파일](../../installer/) (소수
> 인원 파일럿용으로 AWS도 재검토 중이라 이 문서를 다시 다듬는 중). 로그인 게이트웨이
> (`gateway/app.py`) + 사용자별 격리 ECS task 오케스트레이션(`gateway/orchestrator.py`)이
> **App Runner에서 진짜 브라우저로 실제 Cognito 로그인**을 통해 end-to-end로 검증
> 완료됐습니다: 로그인 → `/settings`에서 키 저장 → 사용자 전용 Fargate task 기동 → EFS
> 격리 저장(titanic 데모 시드 포함) → 게이트웨이 프록시 → 실제 대시보드 렌더링까지 전
> 과정 확인. 테스트에 쓴 task/App Runner는 확인 후 다시 정지·PAUSED로 되돌려뒀습니다.

이 라이브 테스트 중 실제로 겪고 고친 리전 관련 버그 3개(App Runner ↔ ECS가 서로 다른
리전에 있어서 생긴 문제들)는 "실제 프로비저닝된 리소스" 아래에 정리했습니다 -- 다음에
다시 배포할 때 똑같이 부딪히지 않도록 남겨둡니다.

이 프로젝트는 AWS에서 **작업 실행형 에이전트**로 배포하는 것을 우선합니다. 웹 서버처럼
항상 떠 있는 앱보다, 사용자별 실험 실행 요청이 들어오면 ECS/Fargate 또는 AWS Batch task를
하나 띄우는 구조가 더 안전합니다.

## 권장 구조

```text
사용자
→ API/운영 서버
→ 사용자별 Secret 확인
→ ECS/Fargate 또는 Batch task 실행
→ EFS에 runtime/state/artifact 저장
→ CloudWatch Logs로 진행 로그 확인
```

핵심 원칙:

- OpenAI/Kaggle 키는 서비스 소유자 키를 공유하지 않습니다.
- 사용자별 키를 Secrets Manager에 저장하고, 해당 사용자 task에만 주입합니다.
- `RESEARCH_AGENT_RUNTIME_DIR`는 EFS 경로로 지정합니다.
- `RESEARCH_AGENT_STORAGE_DIR`는 EFS 공용 루트(`/mnt/research-agent`)로 지정하고, 실험별 하위 경로는 애플리케이션이 관리합니다.
- 같은 사용자/같은 competition은 같은 runtime 경로를 써야 lock이 작동합니다.
- ECS/Batch에서는 대화형 CLI가 아니라 루프 스크립트를 컨테이너의 main command로 실행합니다.

## 이미지 빌드/푸시

CMD에서:

```bat
cd /d C:\Users\USER\Desktop\Research_Agent
set AWS_ACCOUNT_ID=<account-id>
set AWS_REGION=ap-northeast-2
set IMAGE_TAG=latest
scripts\aws_build_push_image.cmd
```

## 제출용 URL 만들기: App Runner

과제 제출용 URL이 필요하면 App Runner가 가장 빠릅니다. 단, App Runner는 서울
`ap-northeast-2` 리전을 지원하지 않으므로 Tokyo `ap-northeast-1`을 사용합니다.
ECR의 `research-agent:latest`
이미지를 웹앱으로 실행하고, `https://...awsapprunner.com` 주소를 생성합니다.

먼저 이미지를 최신 코드로 다시 push합니다.

```bat
cd /d C:\Users\USER\Desktop\Research_Agent
set AWS_ACCOUNT_ID=123456789012
set AWS_REGION=ap-northeast-1
set IMAGE_TAG=latest
scripts\aws_build_push_image.cmd
```

그 다음 App Runner 서비스를 생성합니다.

```bat
scripts\aws_create_apprunner_service.cmd
```

상태 확인:

```bat
aws apprunner list-services --region ap-northeast-1
```

`Status`가 `RUNNING`이 되면 `ServiceUrl` 값이 과제 제출용 URL입니다.

비용을 멈추려면 서비스 ARN을 확인한 뒤 삭제합니다.

```bat
aws apprunner delete-service --service-arn <SERVICE_ARN> --region ap-northeast-1
```

## Task definition

예시 파일:

```text
deploy/aws/task-definition.research-agent.example.json
```

바꿔야 하는 값:

```text
<account-id>
<region>
<user-id>
<competition>
fs-xxxxxxxxxxxxxxxxx
fsap-xxxxxxxxxxxxxxxxx
role 이름
```

## 네트워킹: NAT Gateway 없이 퍼블릭 서브넷 + 퍼블릭 IP

task를 프라이빗 서브넷에 두고 NAT Gateway로 인터넷에 내보내는 구성은 격리 측면에서
더 안전하지만, NAT Gateway가 시간당 고정비(~$0.059/시간, 월 약 $44)에 더해
**지나가는 데이터량에 비례하는 변동비**까지 붙어서 비용을 예측하기 어렵게 만듭니다.

대신 task를 퍼블릭 서브넷에 두고 퍼블릭 IP를 직접 할당하면 NAT Gateway 자체가
필요 없어져 이 비용이 통째로 사라집니다. 인바운드는 Security Group에서 전부
막아두면 되므로(이 task는 어차피 들어오는 연결을 받을 필요가 없음, 실행 요청은
운영 서버가 `run-task`로 보냄) 격리 수준은 실질적으로 크게 낮아지지 않습니다.

```bash
aws ecs run-task \
  --cluster research-agent \
  --task-definition research-agent-worker \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[<public-subnet-id>],securityGroups=[<sg-no-inbound>],assignPublicIp=ENABLED}" \
  --overrides file://deploy/aws/container-overrides.generic.example.json
```

핵심은 `assignPublicIp=ENABLED`와, 서브넷이 인터넷 게이트웨이로 라우팅되는
퍼블릭 서브넷이어야 한다는 것입니다. Security Group은 아웃바운드만 전체 허용하고
인바운드는 규칙을 아예 두지 않으면 됩니다.

## 일반 실험 실행 command

컨테이너 override 예시:

```text
deploy/aws/container-overrides.generic.example.json
```

실행 command:

```bash
python -B scripts/generic_workspace_auto_loop.py \
  --competition <competition-slug> \
  --start-trial trial_001 \
  --max-trials 5 \
  --submit \
  --kaggle-slug <competition-slug> \
  --code-writer \
  --allow-api
```

## Titanic 실행 command

컨테이너 override 예시:

```text
deploy/aws/container-overrides.titanic.example.json
```

```bash
python -B scripts/titanic_auto_submit_loop.py --start trial_004 --end trial_005
```

## 사용자별 Secret

### 운영자 로그인 Secret

현재 파일럿의 간단한 이름/비밀번호 로그인은 AWS에서도 유지한다. 다만 `local-admin` 같은
테스트 기본값을 컨테이너 이미지나 task definition에 넣지 않는다. AWS Secrets Manager의
별도 Secret 두 개를 ECS/App Runner 환경변수 `RESEARCH_AGENT_ADMIN_NAME`,
`RESEARCH_AGENT_ADMIN_PASSWORD`로 주입한다.

AWS 배포 컨테이너에는 `RESEARCH_AGENT_DEPLOYMENT_MODE=aws`를 설정한다. 이 모드에서
`docker_entrypoint.sh`는 두 운영자 환경변수가 없으면 시작을 거부하고, 인증 DB를 영구
저장소의 `auth.sqlite3`로 지정하며 HTTPS 전용 쿠키를 강제한다. 운영자 비밀번호 Secret을
교체해 재배포하면 기존 운영자 세션도 무효화된다.

최소 secret:

```text
research-agent/<user-id>/openai
research-agent/<user-id>/kaggle-username
research-agent/<user-id>/kaggle-key
research-agent/<user-id>/dacon
```

**중요 (실제로 부딪힌 문제)**: `ecs run-task`의 `overrides.containerOverrides[].secrets`는
API 자체에 존재하지 않습니다 -- `environment`는 실행마다 오버라이드할 수 있지만 `secrets`는
**task definition에 고정**해야만 합니다. 그래서 `gateway/orchestrator.py`는 사용자마다
`research-agent-worker-<user-id>`라는 별도 task definition을 (그 사용자가 처음 로그인할 때)
자동으로 하나 등록합니다 -- base task definition을 그대로 복사하되 `secrets`만 그 사용자의
Secrets Manager ARN으로 채운 버전입니다. 등록 자체는 무료/즉시라 매 로그인마다 새로 만들 필요는
없고, 이미 있으면 재사용합니다.

또 하나: `secrets.valueFrom`에는 **완전한 ARN**(Secrets Manager가 이름 뒤에 붙이는 임의
6자리 접미사까지 포함)을 써야 합니다. 이름만 쓰거나 접미사를 뺀 ARN을 쓰면 ECS가
`secretsmanager:GetSecretValue` 대신 `ssm:GetParameters`로 우회 조회를 시도하다 권한 부족으로
실패합니다(`AccessDeniedException: ... ssm:GetParameters`) -- 처음 라이브 테스트에서 실제로
겪은 실패였습니다. `orchestrator.py`의 `_secret_full_arn()`이 `describe_secret`으로 실제 ARN을
조회해서 이 문제를 피합니다.

실행 역할(`research-agent-ecs-execution-role`)에는 기본 `AmazonECSTaskExecutionRolePolicy`만으로는
Secrets Manager를 못 읽습니다 -- `secretsmanager:GetSecretValue`를 `research-agent/*` 범위로
추가한 인라인 정책(`research-agent-secrets-read`)이 이미 붙어 있습니다.

## EFS 디렉터리 예시

```text
/mnt/research-agent/demo_workspaces/<competition>
/mnt/research-agent/experiments/<competition>
/mnt/research-agent/memory/<competition>
/mnt/research-agent/submissions/<competition>
/mnt/research-agent/runtime/<competition>
```

컨테이너 시작 시 `scripts/docker_entrypoint.sh`가 `/app/demo_workspaces`, `/app/experiments`,
`/app/memory`, `/app/submissions` 등을 `RESEARCH_AGENT_STORAGE_DIR` 아래로 연결합니다. 그래서
컨테이너가 교체되어도 실험 상태와 산출물이 EFS에 남습니다.

`RESEARCH_AGENT_RUNTIME_DIR`는 lock/state/log 위치로 사용합니다. 같은 실험의 동시 실행을
막으려면 이 값이 항상 같은 경로여야 합니다.

## 실제 프로비저닝된 리소스 (2026-08-20)

Phase 1 라이브 검증 때 실제로 만든 리소스들 (계정 `123456789012`, 리전 `ap-northeast-2`):

```text
EFS 파일시스템:       fs-0024f60800f5b101a
EFS 액세스 포인트:    fsap-076963a1acba11d9f  (루트 /research-agent, POSIX 1000:1000)
task Security Group:  sg-03f1362bc6f452d07  (인바운드 8080 전체 허용 -- 앱 자체 공유키로 보호)
EFS Security Group:   sg-0226faf2068909466  (인바운드 2049는 task SG에서만)
task definition:      research-agent-worker (base, revision 1 -- secrets 없이 environment/EFS 마운트만)
```

퍼블릭 서브넷(NAT 없음, `assignPublicIp=ENABLED`)은 기존 default VPC의 4개를 그대로 씁니다.
실행 역할은 기존 `research-agent-ecs-execution-role`을 그대로 쓰되 `research-agent-secrets-read`
인라인 정책을 추가했습니다.

`gateway/orchestrator.py` 실행 시 필요한 환경변수:

```text
RESEARCH_AGENT_ECS_SUBNETS=<퍼블릭 서브넷 4개, 콤마 구분>
RESEARCH_AGENT_ECS_SECURITY_GROUPS=sg-03f1362bc6f452d07
RESEARCH_AGENT_GATEWAY_SHARED_SECRET=<임의의 긴 문자열, research_agent 컨테이너와 공유>
```

### App Runner 게이트웨이 쪽 (리전 불일치 때문에 실제로 겪은 문제 3개)

게이트웨이는 App Runner(**ap-northeast-1**)에서 돌고, ECS/EFS/Secrets Manager 인프라는
**ap-northeast-2**에 있습니다 -- 이 리전 차이 때문에 실제 라이브 테스트에서 세 가지가
연달아 터졌고, 전부 고쳤습니다:

1. **`AWS_REGION` 충돌** -- App Runner가 자체적으로 `AWS_REGION=ap-northeast-1`을 컨테이너에
   주입합니다. `orchestrator.py`가 이 값을 그대로 읽어버려서 ECS 클러스터를 엉뚱한 리전에서
   찾다가 `ClusterNotFoundException`. 전용 변수 `RESEARCH_AGENT_ECS_REGION`(기본값
   `ap-northeast-2`)으로 분리해서 해결.
2. **시크릿 저장/조회 리전 불일치** -- `/settings` 페이지(`gateway/app.py`)가
   `cognito_region()`(ap-northeast-1)에 시크릿을 저장했는데, `orchestrator.py`는
   `RESEARCH_AGENT_ECS_REGION`(ap-northeast-2)에서 찾아서 `ResourceNotFoundException`.
   `_secrets_client()`가 `orchestrator.REGION`을 쓰도록 통일.
3. **IAM 권한 누락 2건** -- App Runner 인스턴스 역할에 `secretsmanager:CreateSecret` 계열은
   ap-northeast-1에만 있었고(→ 리전 와일드카드로 확장), `ecs:RunTask`의 `tags` 파라미터를
   쓰려면 `ecs:TagResource`가 별도로 필요한데 처음엔 빠져 있었음(→ 추가).

App Runner 인스턴스 역할(`research-agent-apprunner-instance-role`)에 붙은 인라인 정책:

```text
research-agent-ecs-orchestration  -- ecs:RunTask/StopTask/DescribeTasks/ListTasks/
                                      DescribeTaskDefinition/RegisterTaskDefinition/TagResource,
                                      iam:PassRole(research-agent-ecs-execution-role),
                                      ec2:DescribeNetworkInterfaces,
                                      secretsmanager:DescribeSecret (ap-northeast-2)
research-agent-secrets-read       -- secretsmanager:GetSecretValue/CreateSecret/PutSecretValue/
                                      DescribeSecret/TagResource, 전체 리전(*) research-agent/*
```

App Runner 서비스(`research-agent-gateway`)의 `RuntimeEnvironmentVariables`에 위
`RESEARCH_AGENT_ECS_SUBNETS`/`RESEARCH_AGENT_ECS_SECURITY_GROUPS`/
`RESEARCH_AGENT_GATEWAY_SHARED_SECRET`가 이미 반영돼 있습니다 -- 다시 배포할 때는
`update-service` 후 이미지 태그가 그대로면(`:latest`) `start-deployment`로 강제 재배포해야
실제로 새 이미지가 반영됩니다(태그가 같으면 배포가 트리거 안 될 수 있음, 실제로 겪음).

## 유휴 자동 종료

`gateway/orchestrator.py`의 `start_idle_reaper()`가 게이트웨이 시작 시 백그라운드 스레드로
5분마다(`RESEARCH_AGENT_REAP_INTERVAL_SECONDS`) 떠 있는 사용자 task들을 훑습니다. 각 task에
대해:

1. 마지막 요청(`ensure_user_task` 호출)로부터 20분(`RESEARCH_AGENT_IDLE_THRESHOLD_SECONDS`)
   안 지났으면 건너뜀
2. 20분 넘었으면 그 task의 `/api/status`를 직접 물어봐서 `loop.status`가
   `running`/`starting`/`resuming` 중 하나면 -- 즉 실제로 실험이 도는 중이면 -- 절대 건드리지
   않음
3. 둘 다 아니면(유휴 + 실험도 안 도는 중) `ecs stop-task`

`/api/status` 조회가 실패하면(네트워크 오류, 타임아웃 등) 항상 "실행 중"으로 간주하고 넘어갑니다
-- 확인 못 했다고 실험 중인 task를 잘못 죽이는 것보다는, 유휴 task 하나가 한 사이클 더 도는 게
안전합니다. 다음날 다시 로그인하면 `ensure_user_task`가 알아서 새로 띄웁니다.

## 운영 체크리스트

1. ECR 이미지 push 성공
2. ECS task가 CloudWatch Logs에 Python 시작 로그 출력
3. task role이 사용자 secret만 읽을 수 있음
4. EFS access point에 쓰기 가능
5. `RESEARCH_AGENT_RUNTIME_DIR`에 `auto_loop_state.json` 생성
6. 같은 runtime으로 task 2개 실행 시 lock 충돌로 하나가 거절됨
7. Kaggle 제출이 사용자 계정으로 기록됨
8. OpenAI quota 부족 시 trial이 blocked/failed로 기록되고 secret 값은 로그에 노출되지 않음

## 배포 앱(`research-agent-web`) 끄기/켜기와 비용 (2026-11-19)

지금 실제로 쓰는 배포 앱은 위 App Runner 게이트웨이가 아니라 **ECS 서비스
`research-agent-web`**(클러스터 `research-agent-cluster`, ap-northeast-2)입니다.
앞에 CloudFront(`d3kuosoghzply4.cloudfront.net`, HTTPS)와 로드밸런서가 붙어 있었고, 데이터는
EFS(`fs-0024f60800f5b101a`)에 있습니다. 오토스케일링은 없어서 `desired-count`가 켜고 끄는
스위치입니다.

```bash
aws ecs update-service --cluster research-agent-cluster --service research-agent-web --desired-count 0 --region ap-northeast-2
aws ecs update-service --cluster research-agent-cluster --service research-agent-web --desired-count 1 --region ap-northeast-2
```

**현재 상태: 로드밸런서를 삭제했고 서비스는 꺼져 있습니다.** 로드밸런서가 월 약 $24로 가장
컸기 때문입니다. 남아 있는 것은 대상 그룹, 로드밸런서 보안 그룹(`sg-06c5ce78c4a2f4f6c`, 작업
쪽 방화벽이 이 그룹에서 오는 8080번만 허용합니다), ECS 서비스·작업 정의, EFS, CloudFront입니다.
다시 켜려면 서비스를 먼저 켜지 말고 아래 스크립트를 쓰세요. 로드밸런서가 없는 상태에서 서비스를
켜면 대상 그룹이 어디에도 연결되지 않아 실패할 수 있습니다.

```bash
python scripts/aws_restore_alb.py            # 드라이런: 아무것도 바꾸지 않고 사전 조건·요청 형식만 검증
python scripts/aws_restore_alb.py --apply    # 로드밸런서+리스너 생성 → CloudFront 원본 교체 → 서비스 켜기
```

- CloudFront 주소로 안내했다면 링크는 그대로입니다(원본 교체 반영에 5~15분). 로드밸런서 주소
  (`…elb.amazonaws.com`)를 직접 안내했다면 그 주소는 새로 만들어지므로 다시 알려야 합니다.
- 삭제 전 로드밸런서의 세부 속성(유휴 타임아웃, 태그 등)은 권한이 없어 읽지 못했습니다. 복구본은
  기본값(타임아웃 60초)으로 만들어집니다.
- 복구 스크립트는 삭제 직후 드라이런까지만 검증했고, `--apply` 경로를 실제로 돌려본 적은
  없습니다. 처음 쓸 때는 출력을 지켜보세요.
- 꺼 둔 동안에도 ECR 이미지, EFS, Secrets Manager 비용(합쳐서 월 $3~4 안팎)은 계속 나갑니다.

ECR은 같은 날 정리했습니다: 300개(63GB) 중 쓰는 이미지 2개, 최신 태그 5개, `latest`, 그리고
이들이 참조하는 하위 이미지만 남겨 21개(약 5GB)가 됐습니다. 웹 앱 작업 정의는 이미지를 태그
없이 해시(`sha256:824f9083…`)로 참조하니, **"태그 없는 이미지 삭제" 같은 규칙을 걸면 돌아가는
웹 앱 이미지가 지워질 수 있습니다.**

등록된 실험 7개의 설정은 로컬에 백업해 두었습니다(`backups/deployed_registry_20261119/`,
git 추적 안 됨). EFS는 삭제하지 않았으므로 실험·데이터·계정은 그대로이며, 백업은 보험입니다.
