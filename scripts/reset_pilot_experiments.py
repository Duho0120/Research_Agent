"""Archive pilot history and reopen registered Kaggle experiments, offline only."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from research_agent import simple_yaml
from research_agent.defaults import DEFAULT_STATE, DEFAULT_NOTES
from research_agent.execution_profile import rotate_submission_scope
from research_agent.paths import project_root
from research_agent.state_db import delete_competition, default_db_path
from research_agent.state_db_sync import sync_state_db
from research_agent.store import save_state

TARGETS = ['playground-series-s5e10', 'playground-series-s5e11', 'playground-series-s5e5',
           'playground-series-s6e1', 'playground-series-s6e4', 'playground-series-s6e8', 'ts-forecasting']
NO_UPLOAD = 'Never upload or call Kaggle submission APIs.'
FRAMEWORK_UPLOAD = 'Only the framework may submit to Kaggle after successful validation; model.py must never call submission APIs.'


def safe_path(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    if resolved == root.resolve():
        raise ValueError('Cannot operate on the storage root')
    return resolved


def reset_pilot(*, apply: bool = False) -> dict:
    root = project_root().resolve()
    registered = sorted(folder.name for folder in (root/'competitions').iterdir()
                        if (folder/'execution_profile.yaml').is_file())
    if registered != sorted(TARGETS + ['titanic']):
        raise ValueError('Registered experiment set differs from the approved reset targets')
    auth = root/'auth.sqlite3'
    with closing(sqlite3.connect(f'file:{auth}?mode=ro', uri=True)) as connection:
        users = connection.execute('SELECT user_id FROM auth_users WHERE name = ?', ('\ud14c\uc2a4\ud2b8',)).fetchall()
    if len(users) != 1:
        raise ValueError('Expected exactly one account named test')
    user_id = users[0][0]
    metric_settings = {}
    for slug in TARGETS:
        profile = simple_yaml.load(root/'competitions'/slug/'execution_profile.yaml')
        saved_state = simple_yaml.load(root/'competitions'/slug/'state.yaml', default={})
        competition = saved_state.get('competition') or {}
        metric_settings[slug] = {'metric': profile.get('metric') or competition.get('metric'),
                                 'objective': profile.get('objective') or competition.get('objective')}
        if not metric_settings[slug]['metric'] or metric_settings[slug]['objective'] not in {'maximize','minimize'}:
            raise ValueError('Missing metric settings: ' + slug)
        workspace = safe_path(root, Path(profile['project_root']))
        if workspace != root/'demo_workspaces'/slug or not (root/'competitions'/slug/'container_execution.yaml').is_file():
            raise ValueError('Unexpected managed workspace or missing container contract')
    for slug in registered:
        for state_path in [root/'runtime'/slug/'auto_loop_state.json', root/'runtime'/'auto_loop_state.json']:
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding='utf-8'))
                if state.get('status') in {'running', 'starting', 'resuming'}:
                    raise ValueError('Execution must be stopped before reset')
    summary = {'targets': TARGETS, 'removed': 'titanic', 'unassigned_user_id': user_id, 'apply': apply}
    if not apply:
        return summary
    backup = safe_path(root, root/'backups'/('pilot-reset-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    backup.mkdir(parents=True)
    manifest = []

    def archive(path):
        path = safe_path(root, path)
        if not path.exists():
            return
        destination = safe_path(root, backup/path.relative_to(root))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
        manifest.append(str(path.relative_to(root)))

    def save_copy(path):
        if path.is_file():
            destination = backup/path.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

    for database in [auth, default_db_path()]:
        if database.exists():
            destination = backup/database.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(destination)) as target:
                source.backup(target)
    for slug in registered:
        folder = root/'competitions'/slug
        if slug == 'titanic':
            for parent in ['competitions', 'experiments', 'memory', 'jobs', 'configs', 'submissions', 'data', 'runs', 'demo_workspaces', 'runtime']:
                archive(root/parent/slug)
            delete_competition(slug)
            continue
        profile_path = folder/'execution_profile.yaml'
        profile = simple_yaml.load(profile_path)
        workspace = safe_path(root, Path(profile['project_root']))
        if workspace != root/'demo_workspaces'/slug:
            raise ValueError('Unexpected managed workspace')
        save_copy(profile_path)
        save_copy(folder/'container_execution.yaml')
        save_copy(folder/'state.yaml')
        hashes = []
        log = root/'submissions'/slug/'submission_log.jsonl'
        if log.exists():
            for line in log.read_text(encoding='utf-8-sig').splitlines():
                row = json.loads(line)
                digest = row.get('submission_file_sha256')
                if digest:
                    hashes.append({'trial_id': 'archived/' + str(row.get('trial_id')),
                                   'submission_id': row.get('submission_id'), 'submission_file_sha256': digest})
        prior_ledger = root/'submissions'/slug/'dedup_history.jsonl'
        if prior_ledger.exists():
            hashes.extend(json.loads(line) for line in prior_ledger.read_text().splitlines() if line.strip())
        memory = root/'memory'/slug
        rules = (memory/'rules.md').read_text(encoding='utf-8') if (memory/'rules.md').exists() else ''
        for parent in ['experiments', 'memory', 'jobs', 'submissions', 'runs']:
            archive(root/parent/slug)
        archive(root/'runtime'/slug)
        archive(root/'runtime'/'leaderboards'/slug)
        for name in ['model.py', 'outputs', 'manual_trials', '__pycache__']:
            archive(workspace/name)
        memory.mkdir(parents=True, exist_ok=True)
        (memory/'rules.md').write_text(rules.replace(NO_UPLOAD, FRAMEWORK_UPLOAD), encoding='utf-8')
        (memory/'research_notes.md').write_text(DEFAULT_NOTES, encoding='utf-8')
        (memory/'trial_index.jsonl').write_text('', encoding='utf-8')
        if hashes:
            ledger = root/'submissions'/slug/'dedup_history.jsonl'
            ledger.parent.mkdir(parents=True, exist_ok=True)
            ledger.write_text(''.join(json.dumps(row)+'\n' for row in hashes), encoding='utf-8')
        for name in ['overview.md', 'metric.md', 'data_notes.md']:
            path = folder/name
            if path.exists():
                save_copy(path)
                path.write_text(path.read_text(encoding='utf-8').replace(NO_UPLOAD, FRAMEWORK_UPLOAD), encoding='utf-8')
        for name in ['cohort_verification.json', 'cohort_registration.json']:
            path = folder/name
            if not path.exists():
                continue
            save_copy(path)
            if name == 'cohort_verification.json':
                archive(path)
            else:
                record = json.loads(path.read_text())
                record.update(submission_hold=False, verification_trial_limit=None)
                path.write_text(json.dumps(record,indent=2), encoding='utf-8')
        profile.update(submission_hold=False, kaggle_auto_submit=True)
        simple_yaml.dump(profile, profile_path)
        rotate_submission_scope(slug)
        container_path = folder/'container_execution.yaml'
        container = simple_yaml.load(container_path)
        container['submission_mode'] = 'platform_default'
        simple_yaml.dump(container, container_path)
        state = copy.deepcopy(DEFAULT_STATE)
        prior = simple_yaml.load(backup/'competitions'/slug/'state.yaml', default={})
        state['competition'].update(prior.get('competition') or {})
        state['competition'].update(name=slug, **metric_settings[slug])
        save_state(slug, state)
        delete_competition(slug)
        sync_state_db(slug)
    for name in ['auto_loop_state.json', 'auto_loop.lock', 'pause.request', 'cli_state.json']:
        archive(root/'runtime'/name)
    with closing(sqlite3.connect(auth)) as connection, connection:
        connection.execute('DELETE FROM experiment_assignments WHERE user_id = ? OR competition = ?', (user_id, 'titanic'))
        connection.execute('DELETE FROM execution_start_requests')
        connection.execute('DELETE FROM auth_sessions WHERE user_id = ?', (user_id,))
    summary.update(backup=str(backup), archived_paths=manifest)
    (backup/'reset_manifest.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args=parser.parse_args()
    print(json.dumps(reset_pilot(apply=args.apply)),flush=True)
