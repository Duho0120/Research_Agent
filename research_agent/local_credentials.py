"""Local, single-user API key storage for the standalone installer build.

Same field list and "blank means unchanged" semantics as gateway/app.py's
per-user Secrets Manager settings page, just backed by a JSON file on disk
instead of AWS -- there is exactly one user on a local install, so a
per-user secret store is overkill.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .paths import project_root

# form field name -> (env var this fills in, display label, input type)
CREDENTIAL_FIELDS: list[tuple[str, str, str, str]] = [
    ("openai_api_key", "OPENAI_API_KEY", "OpenAI API Key", "password"),
    ("anthropic_api_key", "ANTHROPIC_API_KEY", "Anthropic API Key", "password"),
    ("kaggle_username", "KAGGLE_USERNAME", "Kaggle Username", "text"),
    ("kaggle_key", "KAGGLE_KEY", "Kaggle API Token / Legacy Key", "password"),
    ("dacon_personal_token", "DACON_PERSONAL_TOKEN", "DACON Personal Token", "password"),
]


def credentials_path() -> Path:
    return project_root() / "credentials.json"


def load_credentials() -> dict[str, str]:
    path = credentials_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, str)}


def save_credentials(values: dict[str, str]) -> None:
    """Merge new values into the existing file; blank values leave the
    existing saved value alone, matching the gateway settings form.
    """
    current = load_credentials()
    for field_name, _, _, _ in CREDENTIAL_FIELDS:
        value = (values.get(field_name) or "").strip()
        if value:
            current[field_name] = value
    path = credentials_path()
    path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")


def credentials_status() -> dict[str, bool]:
    current = load_credentials()
    return {field_name: bool(current.get(field_name)) for field_name, _, _, _ in CREDENTIAL_FIELDS}


def has_any_credentials() -> bool:
    return any(credentials_status().values())


def needs_onboarding() -> bool:
    """Whether the web UI should steer toward /settings.

    False whenever credentials are already usable through *any* path --
    the local file (installer flow), or an env var already set by
    something external to this file (Docker's .env, or an AWS ECS task's
    Secrets Manager injection, see deploy/aws/README.ko.md). Those two
    never touch credentials.json, so gating on the file alone would force
    a working Docker/AWS deployment into a pointless onboarding redirect
    on every request.
    """
    if credentials_path().exists():
        return False
    return not any(os.environ.get(env_var) for _, env_var, _, _ in CREDENTIAL_FIELDS)


def apply_credentials_to_environ() -> None:
    """Fill os.environ from the saved file for any var not already set.

    An explicit environment variable (e.g. set by a developer running from
    source) always wins over the saved file.
    """
    current = load_credentials()
    set_credentials_environ(current)
    # Older deployments stored modern tokens in the legacy key variable.
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if key.startswith("KGAT_") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = key
        os.environ.pop("KAGGLE_KEY", None)


def set_credentials_environ(current: dict[str, str], *, overwrite: bool = False) -> None:
    for field_name, env_var, _, _ in CREDENTIAL_FIELDS:
        value = (current.get(field_name) or "").strip()
        if field_name == "kaggle_key" and value:
            if overwrite:
                os.environ.pop("KAGGLE_API_TOKEN", None)
                os.environ.pop("KAGGLE_KEY", None)
            elif os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"):
                continue
            env_var = "KAGGLE_API_TOKEN" if value.startswith("KGAT_") else "KAGGLE_KEY"
        if value and (overwrite or not os.environ.get(env_var)):
            os.environ[env_var] = value
