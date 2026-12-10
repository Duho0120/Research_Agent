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
