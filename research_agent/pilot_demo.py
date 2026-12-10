from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .paths import project_root
from .state_db import create_pending_action, default_db_path, state_db_connection, upsert_competition


PILOT_EXPERIMENTS = (
    {
        "competition": "pilot-alpha",
        "topic": "수요 예측 점검",
        "metric": "rmse",
        "objective": "minimize",
    },
    {
        "competition": "pilot-beta",
        "topic": "분류 모델 점검",
        "metric": "accuracy",
        "objective": "maximize",
    },
)


def bootstrap_pilot_demo() -> Path:
    root = project_root()
    root.mkdir(parents=True, exist_ok=True)
    db_path = default_db_path()
    for experiment in PILOT_EXPERIMENTS:
        competition = str(experiment["competition"])
        upsert_competition(
            {
                "competition_id": competition,
                "platform": "pilot",
                "topic": experiment["topic"],
                "metric": experiment["metric"],
                "objective": experiment["objective"],
                "status": "ready",
            },
            db_path,
        )
        _create_feedback_request_once(competition, db_path)

    manifest = {
        "mode": "isolated_local_pilot",
        "experiments": [item["competition"] for item in PILOT_EXPERIMENTS],
        "note": "This data root is isolated from the existing research workspace.",
    }
    (root / "pilot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return root


def _create_feedback_request_once(competition: str, db_path: Path) -> None:
    action_id = f"{competition}-pilot-feedback"
    with state_db_connection(db_path) as connection:
        existing = connection.execute(
            "SELECT 1 FROM pending_actions WHERE action_id = ?",
            (action_id,),
        ).fetchone()
    if existing is not None:
        return
    create_pending_action(
        {
            "action_id": action_id,
            "competition_id": competition,
            "trial_id": "trial_001",
            "action_type": "human_review",
            "priority": 3,
            "message": "파일럿 화면과 사용 흐름을 확인해주세요.",
            "payload": _feedback_payload(),
        },
        db_path,
    )


def _feedback_payload() -> dict[str, Any]:
    return {
        "title": "파일럿 사용성 피드백",
        "topic": "pilot_usability",
        "question": "실험 목록, 입장, 읽기 전용 구분이 이해하기 쉬웠나요?",
        "problem": "실제 배포 전에 계정과 실험 배정 흐름을 점검해야 합니다.",
        "interpretation": "사용자가 별도 설명 없이 자신의 실험과 다른 실험을 구분할 수 있어야 합니다.",
        "recommendation": "직접 사용한 뒤 가장 가까운 선택지와 추가 의견을 남겨주세요.",
        "why_user_needed": "실제 사용자만 화면 흐름의 불편함을 판단할 수 있습니다.",
        "execution_supported": False,
        "execution_note": "이 응답은 기능 검증용으로만 기록되며 실제 실험을 실행하지 않습니다.",
        "apply_scope": "next_trial",
        "options": [
            {
                "value": "clear",
                "label": "이해하기 쉬움",
                "impact": "현재 흐름을 유지합니다.",
                "follow_up_action": "record_constraint_only",
            },
            {
                "value": "needs_improvement",
                "label": "개선 필요",
                "impact": "추가 의견을 다음 UI 개선에 반영합니다.",
                "follow_up_action": "record_constraint_only",
            },
        ],
        "default_if_no_response": "아무 변경 없이 파일럿 상태를 유지합니다.",
    }


def main() -> int:
    root = bootstrap_pilot_demo()
    print(f"Pilot test data prepared at {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
