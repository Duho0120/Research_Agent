# AWS Path Migration

AWS 배포에서는 PC 절대 경로(`C:\...`)나 컨테이너 이미지 내부의 임시 경로를 실험 실행 경로로 사용할 수 없다.

실험 등록 시 새 워크스페이스는 EFS의 다음 경로에 생성한다.

```text
/mnt/research-agent/demo_workspaces/<experiment-id>/
```

실행 전 점검:

```powershell
python -B -m research_agent.cli validate-aws-paths --competition <experiment-id>
```

다음 항목 중 하나라도 남아 있으면 AWS 작업을 시작하지 않는다.

- `workspace_source.json`의 PC 경로
- `execution_profile.yaml`의 PC 경로
- EFS 실험 워크스페이스 밖을 가리키는 실행 경로

점검 결과는 `competitions/<experiment-id>/aws_path_readiness.json`과 Markdown 파일로 저장된다. 기존 실험 이관은 실제 후보를 정한 뒤 코드와 데이터를 검토하여 EFS 워크스페이스로 명시적으로 복사하는 별도 작업으로 진행한다.
