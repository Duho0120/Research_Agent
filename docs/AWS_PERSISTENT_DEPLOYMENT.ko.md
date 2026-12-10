# 영속형 AWS 배포

웹 작업과 실험 작업은 모두 EFS 접근점 `fsap-076963a1acba11d9f`를 `/mnt/research-agent`에 마운트한다.
컨테이너 시작 스크립트는 그 경로를 앱의 데이터 루트로 사용한다.

따라서 다음 데이터는 웹 또는 작업 컨테이너가 재시작되어도 유지된다.

- `auth.sqlite3`: 가입 계정, 로그인 세션, 실험 배정, 일일 실행 횟수, Q&A 읽음 기록
- `qa_questions.json`: Discord Q&A 질문과 답변 연결 기록
- `competitions/`, `demo_workspaces/`, `experiments/`, `memory/`, `runs/`, `submissions/`: 등록한 실험과 산출물

## 실행 구성

1. `task-definition.web-persistent.example.json`으로 웹 작업 정의를 등록한다.
2. `task-definition.worker-persistent.example.json`으로 실험 작업 정의를 등록한다.
3. 웹 작업 역할에는 `ecs:RunTask`, `ecs:DescribeTasks`, `ecs:StopTask`, worker 역할 전달을 위한 `iam:PassRole`, EFS ClientMount/ClientWrite를 부여한다.
4. worker 역할에는 EFS ClientMount/ClientWrite를 부여한다. API 키는 작업 정의의 Secrets Manager 참조로만 주입한다.
5. 웹 작업은 HTTPS 종단(기존 App Runner 프록시 또는 HTTPS ALB/CloudFront) 뒤에 둔다. 로그인 쿠키는 HTTPS에서만 전송된다.

웹앱의 `시작`은 AWS 모드에서 로컬 프로세스를 만들지 않는다. 등록된 `container_execution.yaml`을 검증한 뒤 ECS Fargate 작업을 시작한다. 실험 등록은 AWS 환경에서 PC 경로를 받지 않고, 서버의 EFS 워크스페이스와 파일 업로드만 사용한다.
