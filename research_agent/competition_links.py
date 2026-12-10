"""Resolve public competition pages from registered metadata, without networking."""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from . import simple_yaml
from .paths import competition_dir


_SLUG = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}')


def _canonical_page(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        url = urlparse(value.strip())
        if url.scheme != 'https' or url.username or url.password or url.port not in {None, 443}:
            return None
    except ValueError:
        return None
    parts = url.path.strip('/').split('/')
    if url.hostname in {'kaggle.com', 'www.kaggle.com'}:
        if len(parts) >= 2 and parts[0] in {'competitions', 'c'} and _SLUG.fullmatch(parts[1]):
            return 'https://www.kaggle.com/competitions/' + parts[1]
    if url.hostname in {'dacon.io', 'www.dacon.io'}:
        if len(parts) >= 3 and parts[0] == 'competitions' and parts[1] in {'official', 'open'} and re.fullmatch(r'[0-9]+', parts[2]):
            return f'https://dacon.io/competitions/{parts[1]}/{parts[2]}/overview/'
    return None


def competition_page_url(competition: str) -> str | None:
    if not _SLUG.fullmatch(competition):
        return None
    folder = competition_dir(competition)
    try:
        profile = simple_yaml.load(folder / 'execution_profile.yaml', default={})
    except (OSError, ValueError):
        profile = {}
    profile = profile if isinstance(profile, dict) else {}
    for key in ['competition_url', 'source_url', 'kaggle_url', 'dacon_url']:
        page = _canonical_page(profile.get(key))
        if page:
            return page
    # Existing registrations may retain their supplied link only in a source
    # record or a competition document. Prefer it to guessing a DACON subtype.
    for name in ['workspace_source.json', 'cohort_registration.json']:
        try:
            record = json.loads((folder / name).read_text(encoding='utf-8'))
            if isinstance(record, dict):
                for key in ['competition_url', 'source_url', 'url']:
                    page = _canonical_page(record.get(key))
                    if page:
                        return page
        except (OSError, ValueError):
            pass
    platform = str(profile.get('platform') or '').casefold()
    if platform == 'kaggle' or profile.get('kaggle_competition_slug'):
        slug = str(profile.get('kaggle_competition_slug') or competition).strip()
        page = _canonical_page(slug)
        if page:
            return page
        if _SLUG.fullmatch(slug):
            return 'https://www.kaggle.com/competitions/' + slug
    identifier = str(profile.get('dacon_competition_id') or competition).strip()
    try:
        overview = (folder / 'overview.md').read_text(encoding='utf-8')
        for candidate in re.findall(r'https://[^\s<>"\)]+', overview):
            page = _canonical_page(candidate)
            if page and (platform != 'dacon' or f'/{identifier}/' in page):
                return page
    except OSError:
        pass
    if platform == 'dacon' or profile.get('dacon_competition_id'):
        if re.fullmatch(r'[0-9]+', identifier):
            return f'https://dacon.io/competitions/official/{identifier}/overview/'
    return None
