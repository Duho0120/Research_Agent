"""Lossless deduplication and role-specific prompt views; stored evidence stays intact."""
from copy import deepcopy
import re


def deduplicate_settings(settings, shared, *, location):
    """Only remove exact copies of fields already present in this same prompt."""
    result = deepcopy(settings)
    if not isinstance(result, dict):
        return result
    prepared = result.get('prepared_data')
    if not isinstance(prepared, dict):
        return result
    references = {}
    for key in ('data_catalog', 'input_contract'):
        if prepared.get(key) is not None and prepared.get(key) == shared.get(key):
            del prepared[key]
            references[key] = location[key] if isinstance(location, dict) else f'{location}.{key}'
    if references:
        prepared['same_prompt_references'] = references
    return result


# These fields describe execution progress, not the configuration of an attempt.
# Unknown fields remain, including arbitrary optimizer/model hyperparameters.
_TELEMETRY = {'role', 'epoch', 'loss', 'accuracy', 'training_accuracy',
              'elapsed_seconds', 'training_seconds', 'fit_seconds', 'scope'}


def evidence_for_prompt(evidence, *, role, axis=None):
    """Keep prerequisites/references verbatim; narrow only optional general history."""
    result = deepcopy(evidence)
    if not isinstance(result, dict) or not isinstance(result.get('attempt_history'), list):
        return result
    history = result['attempt_history']
    if role == 'code_writer' and axis:
        selected = [row for row in history if row.get('axis') == axis]
        result['attempt_history'] = selected
        omitted = len(history) - len(selected)
        if omitted:
            result['prompt_history_view'] = {
                'role': role, 'axis': axis, 'unrelated_attempts_omitted': omitted,
                'note': 'Only optional general history is filtered. Explicit references, '
                        'required attempted values and prerequisite checks are unchanged.'}
    elif role == 'planner':
        changed = False
        for row in history:
            if axis and row.get('axis') == axis:
                continue
            settings = row.get('settings')
            if isinstance(settings, dict):
                # A string-valued "loss" can name a configured objective rather
                # than a measured training loss. Retain such configuration.
                filtered = {key: value for key, value in settings.items()
                            if key not in _TELEMETRY or
                            (key in {'loss', 'accuracy'} and not isinstance(value, (int, float)))}
                changed |= filtered != settings
                row['settings'] = filtered
        if changed:
            result['prompt_history_view'] = {
                'role': role, 'active_axis': axis,
                'note': 'All general-history attempts and configuration values are retained; '
                        'progress telemetry is omitted outside the active axis. '
                        'Explicit references and required evidence are unchanged.'}
    return result


def cache_stable_prefix(payload, *, boundary, provider='openai'):
    """Modern Responses API: cache stable text only, without changing message roles/text.

    Older models/providers keep their original payload. Short prefixes are valid
    but may not reach the API's minimum cacheable length; no savings are assumed.
    """
    model = str(payload.get('model', ''))
    match = re.match(r'^gpt-(\d+)(?:\.(\d+))?(?:-|$)', model)
    if provider != 'openai' or not match:
        return payload
    version = (int(match[1]), int(match[2] or 0))
    if version < (5, 6):
        return payload
    result = deepcopy(payload)
    for message in result.get('input', []):
        text = message.get('content')
        if message.get('role') != 'user' or not isinstance(text, str):
            continue
        boundaries = (boundary,) if isinstance(boundary, str) else tuple(boundary)
        # The final boundary is mandatory; an optional earlier boundary can
        # preserve shared contract/sample context when the baseline code changes.
        if not boundaries or text.find(boundaries[-1]) <= 0:
            return payload
        offsets = sorted({text.find(mark) for mark in boundaries if text.find(mark) > 0})
        if len(offsets) > 4:
            return payload
        blocks = []
        start = 0
        for offset in offsets:
            blocks.append({'type': 'input_text', 'text': text[start:offset],
                           'prompt_cache_breakpoint': {'mode': 'explicit'}})
            start = offset
        blocks.append({'type': 'input_text', 'text': text[start:]})
        message['content'] = blocks
        result['prompt_cache_options'] = {'mode': 'explicit', 'ttl': '30m'}
        return result
    return payload
