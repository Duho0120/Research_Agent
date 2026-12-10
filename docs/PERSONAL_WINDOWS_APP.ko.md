# 개인용 윈도우 앱

## 실행

바탕화면 `Research Agent Personal` 바로가기로 실행하면 기존 프로젝트 폴더의 로컬 실험을 연결한다.
실행 파일과 실험 데이터를 이동하거나 복사하지 않으며 바로가기 인수로 `--data-dir`만 지정한다.
바로가기는 `installer/create_personal_shortcut.ps1`에서 생성한다.

2026-10-16 B안 제어창 업데이트는 실행 중인 기존 앱과 충돌하지 않도록
`dist_personal_control/ResearchAgentPersonal/ResearchAgentPersonal.exe`에 별도 패키징한다.
바로가기는 `-ExecutablePath`로 이 실행 파일에 연결할 수 있으며 데이터 경로는 그대로 유지한다.
열려 있는 구버전 창에는 즉시 반영되지 않으므로 다음 실행에는 바탕화면 바로가기를 사용한다.

2026-10-17 로컬 실행 상태 복구 업데이트는 `dist_personal_recovery/ResearchAgentPersonal/ResearchAgentPersonal.exe`에 패키징한다.
PID 없는 오래된 활성 상태는 시작 유예(60초)와 잠금 lease를 확인한 뒤 복구한다.
AWS 실행 상태에는 로컬 PID 판정을 적용하지 않으며, Windows 프로세스 생존 확인은 종료 신호 대신
읽기 전용 프로세스 핸들을 사용한다. 기존 상태 백업은 로컬 runtime의 `backups` 아래에 보관한다.

삭제 확인 복원 및 저장 인증정보 우선 적용 버전은 `dist_personal_confirm/ResearchAgentPersonal/ResearchAgentPersonal.exe`다.
개인 앱은 삭제창을 열면 바로 `실험명 지우기` 입력란을 표시하며 정확히 일치해야 삭제 버튼이 활성화된다.
입력값은 다시 열 때 초기화하고 서버에서도 확인 문구를 검증한다. 실제 삭제는 사용자만 수행한다.
개인 앱에서 저장한 API 설정은 재시작할 때 상속 환경변수보다 우선한다. 공유 웹/컨테이너의 환경변수 우선 정책은 그대로다.

`dist_personal/ResearchAgentPersonal/ResearchAgentPersonal.exe`를 실행한다.
브라우저를 열거나 주소를 입력할 필요 없이 WebView2 기반 독립 창이 열린다.
같은 폴더의 `_internal`도 필요하므로 실행 파일만 다른 곳으로 이동하지 않는다.

기본 데이터 위치는 `C:\Users\USER\ResearchAgent`다. 기존 실행 파일의 개인 데이터 경로를 유지하며,
프로젝트 폴더의 실험 기록을 자동으로 복사하거나 이동하지 않는다.

프로젝트 폴더에 있는 기존 로컬 실험을 사용하려면:

```powershell
& "C:\Users\USER\Desktop\Research_Agent\dist_personal\ResearchAgentPersonal\ResearchAgentPersonal.exe" --data-dir "C:\Users\USER\Desktop\Research_Agent"
```

## 분리 범위

- 개인 앱 진입점은 `research_agent.desktop_app`, 빌드 진입점은 `installer/personal_launcher.py`다.
- 개인용 화면 장식은 웹과 분리하며, 공통 기능은 `web_app.py`를 재사용한다.
- 개인 창에는 내 실험 대시보드, 실험 선택/등록/제어, API 설정, AI 채팅, 인사이트 및 산출물·결과 상세를 유지한다.
- 개인 화면 디자인은 `desktop_view.py`에 분리했다. 왼쪽에 기존 실험 목록을 표시하고, 한글 상태·회차 표·아이콘 도구 모음과 간결한 결과 요약을 사용한다.
- Lucide 및 앱 아이콘은 로컬 자산이므로 화면을 띄우는 데 외부 CDN 연결이 필요하지 않다.
- 회원가입·로그인·공지·사용자 관리·운영자 Q&A·사용자별 할당과 일일 제한은 개인용 화면에 제공하지 않는다.
- 인증 및 ECS 실행 환경변수가 상속돼도 개인 프로세스에서는 끄고 로컬 실행을 사용한다.
- 실행 중인 실험을 닫을 때 취소, 현재 회차 이후 중단, 백그라운드 계속 실행 중 선택한다. 학습 프로세스를 강제 종료하지 않는다.
- 기존 단일-trial 실행, 다음-trial 인사이트 정책과 중복 제출 처리 등 실험 엔진 정책은 변경하지 않는다.
- 등록하거나 실행한다고 비용이 발생하지 않는다는 뜻은 아니다. 실제 LLM·학습·제출은 기존 프로필과 개인 API 설정을 사용한다.

## 실험 제어 사용량

B안 제어창은 왼쪽에 실행 횟수와 다음 회차 정보를, 오른쪽에 직전 회차의 단계·API·모델별
토큰과 추정 비용을 표시한다. 사용량은 제어창을 열 때만 인증된 API로 조회한다.
기록이 없는 회차는 미집계, 실행 이력이 없으면 아직 실행한 회차가 없다고 표시한다.
미등록 모델 단가는 계산 불가로, 일부만 집계되면 일부 집계/일부 계산으로 구분한다.
기존 회차 상세와 동일한 비용 정책을 사용하며 실제 청구 금액이나 다음 회차 예산을 보장하지 않는다.

## 내부 서버

독립 창 내부에서는 기존 엔진과 화면을 재사용하기 위해 HTTP 요청을 사용한다.
서버는 `127.0.0.1`의 임의 포트에만 바인딩한다. 고정 8080 서버를 띄우거나 외부 인터페이스로 공개하지 않는다.
앱 세션 전용 토큰과 HttpOnly/SameSite 쿠키로 보호하며 외부 Origin/Host 요청을 거부한다.
앱 창을 닫으면 내부 서버도 종료한다. Kaggle 등 외부 링크는 사용자가 클릭할 때 기본 브라우저로 연다.

## 대회별 지식 그래프

개인 앱에서 대회를 선택하고 **논문 검토 → 지식 그래프**를 연다.
노드에서 핵심 설명, 개념, 상세 근거와 관련 기록을 확인할 수 있다.
앱은 데이터 폴더의 `paper_review/<대회 ID>/knowledge_graph.json`을 읽는다.
별도 `RESEARCH_AGENT_PAPER_REVIEW_ROOT`를 설정한 경우 해당 경로를 사용한다.

다른 대회에 연결하려면 Knowledge의 해당 프로젝트에서 내보낸 JSON을 대회 ID로 등록한다.
Knowledge 프로젝트 ID와 앱 대회 ID는 서로 다를 수 있다.

```powershell
$knowledge = "C:\Users\USER\Desktop\Research_Agent-Knowledge"
$env:PYTHONPATH = Join-Path $knowledge "src"
$env:PYTHONIOENCODING = "utf-8"
& "$knowledge\.venv\Scripts\python.exe" -m research_knowledge.cli --data "<Knowledge 저장소 폴더>" candidate-graph --project "<Knowledge 프로젝트 ID>" | Set-Content -Encoding utf8 graph-export.json
if ($LASTEXITCODE -ne 0) { throw "Knowledge 내보내기 실패" }
python scripts/import_knowledge_graph.py --data-dir "<개인 앱 데이터 폴더>" --competition "<대회 ID>" --graph graph-export.json
```

그래프를 갱신할 때 같은 경로에 다시 등록하고 페이지를 새로 열면 된다.

개인 앱의 사이드바에서 **전체 지식 그래프**, 현재 실험 대시보드에서 **이 실험의 지식 그래프**를 연다. 전체 화면에는 공용 논문 발췌와 방법을 표시한다. 실험별 화면에는 정리된 기존 지식과 새로 완료된 회차에서 얻은 관찰을 표시한다. 노드의 **회차 열기**에서 기준과 후보의 원래 기록을 확인할 수 있다.

회차 관찰은 앱에서 이 기능을 적용한 뒤 완료된 회차부터 생성한다. 로컬 규칙이 평가 조건 변경이나 로컬·제출 결과의 불일치처럼 후속 판단에 필요한 사례를 고른다. OpenAI 키가 설정돼 있으면 저비용 모델이 변경 유형, 점수 방향, 검증 조건 변경 여부, 제출 파일 중복 여부를 받아 제목과 해석을 작성한다. 토큰과 추정 비용은 노드 생성 기록에 남긴다. 호출이 실패하거나 응답이 형식에 맞지 않으면 로컬 문장을 표시한다.

## 논문 조사 제안

다음 회차 계획기가 현재 개선축에서 기록과 로컬 비교로 풀 수 없는 질문을 제안하면 대회 상세의 **논문 검토**에 표시한다.
유효한 제안이 있으면 자동 루프는 다음 회차 실행 전 대기한다. 조사 건너뛰기나 결과 검토 후 앱에서 이어서 실행할 수 있다.
**기존 지식 확인**은 로컬 조회를 수행한다. **외부 조사 승인** 전에 표시된 실험 정보, 현재 프로젝트의 조회 근거와 비용 범위를 검토한다.
외부 조사 결과에 대한 위키 승인과 다음 실험 검토안 생성은 각각 별도 동작이다. 검토안은 원문 근거와 변경 전후, 고정 요소를 포함해 별도로 보존한다.
검토안에서 **다음 회차에 반영** 또는 **기존 계획으로 계속**을 선택한다. 채택 후 실험을 재개하면 계획기가 현재 기준과 변경 범위, 동일 조건의 실행 기록을 확인하고 지정된 회차의 계획서를 작성한다.
계획서는 변경 전후 값, 유지할 조건, 원문 페이지와 성공·기각 기준을 담는다. 실험 실행은 앱의 기존 재개 흐름을 따른다.

논문 후보를 채택한 회차가 끝나면 실제 코드 작성에 사용한 계획의 연결 정보로 원래 논문 계획을 찾아 로컬 결과를 저장한다. 측정값, 당시 평가·모델 조건과 원래 계획의 연결이 대회별 지식에 남고 다음 조사와 그래프에서 조회된다. 이 저장은 모델 API를 호출하지 않는다.
저장에 문제가 생기면 대회 폴더의 `outbox`에 입력을 남기며 논문 검토 화면의 **결과 지식 저장 다시 확인**에서 재처리할 수 있다. 같은 실행의 같은 결과는 중복 등록하지 않는다. 실패한 실행 뒤 새 실행이 완료되면 두 기록을 보존한다.

논문 작업은 별도 Knowledge 체크아웃의 `.venv`에서 실행한다. 기본 경로는 앱 소스 옆의 `Research_Agent-Knowledge`이다.
배치가 다르면 `RESEARCH_AGENT_PAPER_APP_SOURCE`에 앱 소스, `RESEARCH_AGENT_KNOWLEDGE_ROOT`에 Knowledge 체크아웃 경로를 지정한다.
앱은 대회별 논문 요청 저장소와 공용 비용 원장을 사용한다. 그래프 JSON은 검토용 스냅샷이다. 과거 근거를 새 조사에서 찾으려면 원본 Knowledge SQLite와 그 안의 프로젝트 ID를 지정해 가져온다.

### 후속 구현 계획

이번 수정은 지식 그래프에서 보여주는 노드, 연결, 설명에 적용한다. 회차별 점수와 조건은 기존 SQLite 실험 기록을 참조한다.

- 실험별 지식 그래프에서는 논문 조사에서 얻은 아이디어, 실험 과정에서 얻은 관찰과 후속 아이디어, 공용 아이디어를 적용하고 배운 점을 보여준다. 해당 논문 근거와 실험 회차를 연결한다. 같은 비교의 해설과 원본 기록은 한 노드에서 읽을 수 있게 한다.
- 전체 지식 그래프에서는 여러 실험에서 재사용할 수 있는 논문 지식을 보여준다. 각 노드에서 방법, 작동 원리, 적용 조건, 원문 근거를 확인할 수 있게 한다.

별도 후속 항목으로 회차에서 논문 조사 내역을 여는 화면과, 원문 근거·적용 조건이 정리된 논문 지식의 자동 등록을 둔다. 에이전트의 공용 지식 조회 시점은 논문 조사 요청으로 한정한다.

```powershell
$env:PYTHONPATH = "$knowledge\src"
& "$knowledge\.venv\Scripts\python.exe" -m research_agent.paper_history --review-root "<앱 데이터>\paper_review" --competition "<대회 ID>" --database "<과거 저장소>\knowledge.sqlite3" --source-project "<과거 Knowledge 프로젝트 ID>"
```

이 작업은 앱 소스 폴더에서 실행한다. 선택한 프로젝트 후보와 연결된 발췌문, 측정 기록, 시도를 해당 대회에 복사한다. 조회는 기존 로컬 검색으로 이루어지며, 외부 분석에 조회된 기록이 포함되면 논문 검토 화면에서 범위를 확인한 뒤 승인한다.

공개 출처를 확인한 발췌문은 공용 검색에 등록할 수 있다. 현재 실험에서 논문 근거가 검색되지 않으면 공용 발췌문을 최대 두 개까지 조회하고, 외부 전송 승인 화면에 출처를 함께 표시한다. 다른 실험의 측정값은 조건 차이가 표시된 로컬 참고 항목으로만 보여준다.

```powershell
& "$knowledge\.venv\Scripts\python.exe" -m research_agent.shared_paper_knowledge --review-root "<앱 데이터>\paper_review" --competition "<대회 ID>" --evidence "<발췌문 ID>" --public-url "<확인한 공개 원문 URL>"
```

공용 방법 노트는 `--method-json`으로 검토한 제목, 요약, 적용 조건과 발췌문 ID를 등록한다. `--export-vault`를 실행하면 `paper_review/_shared_vault`에 그래프 노드와 연결을 Markdown으로 내보낸다. Obsidian에서 이 폴더를 볼트로 열 수 있다. 내보내기는 명시적으로 다시 실행해 갱신한다.

## 빌드

```powershell
.build_venv\Scripts\python.exe -m pip install -r installer/requirements-personal.txt
.build_venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath dist_personal --workpath build_personal installer/personal_app.spec
```

실험 하위 프로세스가 frozen `sys.executable`을 사용하는 경우에도 스크립트, `-m`, `-c` 실행을 처리한다.
Windows loky worker의 positional pipe handle은 stdlib `freeze_support`보다 먼저 분기하고,
부모 PID를 함께 전달해 부모 프로세스의 핸들을 복제한다. 일반 stdlib worker 인수는 기존 처리로 보낸다.
joblib resource tracker가 사용하는 `-B -S -I -c` 등의 인터프리터 플래그도 GUI 대신 worker 경로에서 처리한다.
패키지 내부의 Windows 프로세스 병렬은 별도 호환성 문제가 남아 있으므로, frozen Windows worker에는
[joblib의 공식 parallel_config](https://joblib.readthedocs.io/en/stable/generated/joblib.parallel_config.html)의 backend="threading" 기본값을 적용한다. 순차 실행으로 바꾸는 것은 아니며,
외부 Python으로 실행하는 기존 프로필이나 소스 실행에는 적용하지 않는다. 코드에서 명시적으로 loky/process
backend를 강제하는 작업은 별도 Python 실행 프로필을 사용해야 한다. 프로세스 병렬 호환성을 완전히 해결했다고 간주하지 않는다.
실험 엔진과 기본 sklearn·Arrow·제출 라이브러리를 번들에 포함한다. 모델 코드가 추가로 요구하는 라이브러리나
별도 Python 환경은 해당 실험의 실행 프로필에서 관리해야 한다.

## 검증

- 앱 단위 및 기존 웹 인증·성능·개인 API 설정 회귀 테스트 60개 통과.
- 실제 WebView2 창의 대시보드와 새 실험 등록/실험 제어 팝업 확인.
- 1440px 및 1000px 창 화면 확인. 가로 넘침 0px, JavaScript 오류 없음.
- 학습용 확인은 작은 합성 데이터와 worker 구동만 사용한다. 실제 대회 trial이나 유료 API 호출·제출은 실행하지 않는다.
- 최종 EXE의 합성 데이터 LogisticRegression 학습 및 joblib 2작업 스레드 병렬 확인: exit 0, 예측 [0,0,0,1,1,1], 결과 [1,2], ThreadingBackend. 기록은 .tmp/personal-worker-threaded.json.
- 최종 EXE 실제 창에서 기존 실험 6개, 아이콘 102개, 가로 넘침 0px 및 JavaScript 오류 없음 확인. 기록은 .tmp/personal-window-browser-qa.json.
- 바탕화면 C:\Users\USER\Desktop\Research Agent Personal.lnk 생성 및 TargetPath / --data-dir / IconLocation 확인. 일반 실행에는 검증용 디버깅 포트를 사용하지 않는다.
