"""Competition-level submission controls, independent of execution requests."""
from typing import Any

from . import simple_yaml
from .execution_profile import is_personal_profile
from .paths import competition_dir


def submission_settings(competition: str) -> dict[str, Any]:
    try:
        value = simple_yaml.load(competition_dir(competition) / 'execution_profile.yaml', default={})
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def submission_is_held(competition: str, profile: dict[str, Any] | None = None) -> bool:
    profile = profile if profile is not None else submission_settings(competition)
    return bool(profile.get('submission_hold', False))


def automatic_submission_allowed(competition: str, profile: dict[str, Any] | None = None) -> bool:
    profile = profile if profile is not None else submission_settings(competition)
    return (not is_personal_profile(profile) and not submission_is_held(competition, profile)
            and profile.get('kaggle_auto_submit') is not False)


SUBMISSION_HOLD_MESSAGE = '사용자 모집 전 검증 기간으로 제출이 보류되어 있습니다. 제출 허용을 요청한 뒤 사용할 수 있습니다.'
