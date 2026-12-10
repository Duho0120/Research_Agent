# 개별 실행 가이드 (Docker)

Research Agent를 자기 컴퓨터(또는 자기 서버)에서 혼자 쓰는 방법입니다. 로그인이나
저희 쪽 서버 없이, 이 컨테이너 하나로 실험 등록부터 코드 작성, 실행, 제출까지
전부 됩니다.

## 필요한 것

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) 설치 및 실행 중
- 자기 OpenAI(또는 Anthropic) API 키
- (Kaggle 대회에 제출할 계획이면) Kaggle 계정의 username/key
- (DACON 대회에 제출할 계획이면) DACON 개인 토큰

키 비용은 각자 자기 계정으로 청구됩니다. 이 이미지는 저희 서버에 전혀 연결되지
않습니다.

## 1. 이미지 받기

```bash
docker pull dduro/research-agent:latest
```

## 2. 크레덴셜 파일 준비

실행 폴더에 `.env` 파일을 만들고 필요한 값만 채우세요 (안 쓰는 플랫폼은 비워둬도
됩니다).

```env
OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
KAGGLE_USERNAME=your-kaggle-username
KAGGLE_KEY=your-kaggle-key
DACON_PERSONAL_TOKEN=your-dacon-token
# 실험 1회 차가 2시간을 넘어갈 수 있는 컴퓨터라면 주석을 풀어 늘리거나(초 단위) 0으로 완전히 끄세요.
# 이 이미지는 AWS 배포에도 그대로 쓰이기 때문에 기본값(2시간)이 켜져 있습니다 -- 무한루프 버그가
# 클라우드 비용을 계속 불리는 걸 막기 위한 장치이며, 개인 컴퓨터에서는 그 이유가 적용되지 않습니다.
# RESEARCH_AGENT_MAX_RUNTIME_SECONDS=0
```

## 3. 실행

```bash
docker run -d \
  --name research-agent \
  -p 8080:8080 \
  --env-file .env \
  -v "$(pwd)/research-agent-data:/mnt/research-agent" \
  dduro/research-agent:latest
```

- `-v "$(pwd)/research-agent-data:/mnt/research-agent"`: 실험 기록, 산출물, 로컬
  SQLite DB가 컨테이너를 지워도 남도록 로컬 폴더에 저장합니다. 컨테이너를
  재생성해도 이 폴더만 유지하면 지금까지의 실험이 그대로 남습니다.
- Windows PowerShell에서는 `$(pwd)` 대신 `${PWD}`를 쓰세요.

## 4. 접속

브라우저에서 http://localhost:8080 을 엽니다.

## 5. 끄기 / 다시 켜기

```bash
docker stop research-agent   # 끄기 (데이터는 -v로 마운트한 폴더에 그대로 남음)
docker start research-agent  # 다시 켜기
```

완전히 지우려면:

```bash
docker rm -f research-agent
```
(마운트한 `research-agent-data` 폴더는 남아있으니, 직접 지우기 전까지는 실험
기록이 보존됩니다.)

## 업데이트

새 버전이 나오면:

```bash
docker pull dduro/research-agent:latest
docker rm -f research-agent
# 3번 실행 명령을 다시 실행
```
