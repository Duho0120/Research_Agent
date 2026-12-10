"""Researcher-granted pre-authorization for repeated, unchanged external-processing scope.

This never substitutes for the external approval itself (`research_knowledge.paper_service
.grant_external`, documented there as "a trusted user action, never a model decision or
runtime callback"). It only records that the researcher already made that trusted decision
once for a given cost/model scope, so a later request matching the same scope can reuse it
without a fresh click. A request outside that scope (a different cost policy, a different
model, or one that newly pulls in shared public excerpts) always falls back to the normal,
explicit approval step.
"""
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .paper_review_bridge import _identifier, review_root


def _path(competition):
    root = review_root()
    if root is None:
        raise ValueError("논문 검토 경로를 설정해 주세요.")
    path = root / _identifier(competition) / "pre_authorization.json"
    if path.resolve() != path:
        raise ValueError("사전승인 경로를 확인해 주세요.")
    return path


@contextmanager
def locked(competition):
    """Cross-process lock: the researcher's desktop_app process (revoke) and the
    separate Knowledge-worker subprocess (the read-then-grant in paper_proposal.run)
    must never interleave, or a revoke could lose to an in-flight auto-grant that
    read the authorization just before it was cancelled."""
    path = _path(competition).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _scope(policy):
    return {"per_request_krw": policy.get("per_request_krw"), "daily_krw": policy.get("daily_krw"),
            "model": policy.get("model")}


def _generation_path(competition):
    root = review_root()
    if root is None:
        raise ValueError("논문 검토 경로를 설정해 주세요.")
    path = root / _identifier(competition) / "pre_authorization_generation.txt"
    if path.resolve() != path:
        raise ValueError("사전승인 경로를 확인해 주세요.")
    return path


def generation(competition):
    """A counter that every revoke() bumps, even if nothing was active at the time.

    A checkbox submission captures this value before its worker is dispatched; the
    worker may only create the authorization if the counter has not moved since, so
    a revoke clicked while that worker is in flight cannot be undone by a delayed,
    already-queued opt-in. Only a genuinely missing counter defaults to 0 - any other
    read/parse failure propagates, so a transient glitch fails closed (no grant)
    instead of silently matching a stale caller's expectation.
    """
    try:
        text = _generation_path(competition).read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    text = text.strip()
    if not text:
        raise ValueError("사전승인 취소 기록이 비어 있습니다. 사전승인 상태를 다시 확인해 주세요.")
    return int(text)


def _write_atomic(path, write_body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        write_body(stream)
    try:
        for attempt in range(6):
            try:
                pending.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.02)
    finally:
        pending.unlink(missing_ok=True)


def _write_json(path, record):
    _write_atomic(path, lambda stream: json.dump(record, stream, ensure_ascii=False, indent=2))


def _write_text(path, text):
    _write_atomic(path, lambda stream: stream.write(text))


def active(competition, policy):
    """Return the matching pre-authorization record, or None if absent/scope-mismatched/malformed."""
    try:
        record = json.loads(_path(competition).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (not isinstance(record, dict) or record.get("granted_by") != "researcher"
            or not isinstance(record.get("granted_at"), str) or not record["granted_at"].strip()
            or not isinstance(record.get("note"), str) or not record["note"].strip()
            or record.get("scope") != _scope(policy)):
        return None
    return record


def _build(policy, note):
    if not isinstance(note, str) or not note.strip():
        raise ValueError("사전승인 메모가 필요합니다.")
    return {"scope": _scope(policy), "granted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": note.strip(), "granted_by": "researcher"}


def grant(competition, policy, *, note):
    """Record an explicit researcher decision to skip repeat consent for this exact scope."""
    record = _build(policy, note)
    with locked(competition):
        _write_json(_path(competition), record)
    return record


def grant_if_current(competition, policy, *, note, expected_generation):
    """Like grant(), but only if no revoke happened since `expected_generation` was
    captured - so a worker dispatched from a checked checkbox cannot resurrect an
    authorization the researcher cancelled while that worker was still running."""
    record = _build(policy, note)
    with locked(competition):
        if generation(competition) != expected_generation:
            return None
        _write_json(_path(competition), record)
    return record


def revoke(competition):
    with locked(competition):
        _write_text(_generation_path(competition), str(generation(competition) + 1))
        try:
            os.remove(_path(competition))
        except FileNotFoundError:
            pass
