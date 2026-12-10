"""Read-only historical source, kept separate from observed execution settings."""
import ast
import hashlib
import re

from .paths import trial_dir


CAPABILITIES = ('historical_source_inspection', 'training_preflight')
MAX_REFERENCE_CHARS = 60000


def _symbol_index(tree):
    result = {}
    def visit(nodes, prefix=''):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                result[name] = node
                if isinstance(node, ast.ClassDef):visit(node.body, name + '.')
    visit(tree.body)
    return result


def _snapshot_sources(competition, reference):
    folder = trial_dir(competition, reference) / 'internal/code_snapshot'
    if not folder.is_dir() or folder.is_symlink():return []
    result = []
    for path in sorted(folder.rglob('*.py')):
        if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):continue
        try:
            text = path.read_text(encoding='utf-8-sig')
            tree = ast.parse(text)
        except (OSError, ValueError, SyntaxError):continue
        result.append((path.relative_to(folder).as_posix(), text, tree, _symbol_index(tree)))
    return result


def build_source_evidence(competition, trial, plan, *, references=(), code_base=None):
    """Explicit requirements are mandatory; legacy symbol hints remain descriptive.

    Never execute, restore or infer runtime settings from these source excerpts.
    Missing optional historical symbols are exposed as unknown, not invented.
    """
    issues = []
    requested = plan.get('source_code_requirements', [])
    if not isinstance(requested, list):
        issues.append('source_code_requirements must be a list')
        requested = []
    explicit = {}
    for item in requested:
        if (not isinstance(item, dict) or set(item) != {'trial_id','symbols'} or
            not isinstance(item.get('trial_id'), str) or not re.fullmatch(r'trial_\d+', item['trial_id']) or
            not isinstance(item.get('symbols'), list) or not item['symbols'] or
            any(not isinstance(s, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', s) for s in item['symbols'])):
            issues.append('Invalid historical source requirement')
            continue
        if int(item['trial_id'][6:]) >= int(trial[6:]):
            issues.append('Historical source must belong to an earlier trial: ' + item['trial_id'])
            continue
        explicit.setdefault(item['trial_id'], set()).update(item['symbols'])
    verification = plan.get('change_verification') or {}
    required = verification.get('required_capabilities', []) if isinstance(verification, dict) else []
    if not isinstance(required, list) or any(not isinstance(item,str) or item not in CAPABILITIES for item in required):
        issues.append('Verification requires unavailable execution capabilities')
    hints = plan.get('required_code_symbols') or []
    hints = {s for s in hints if isinstance(s,str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*',s)} if isinstance(hints,list) else set()
    identities = set(references) | set(explicit)
    if code_base:identities.add(code_base)
    catalog = {}
    excerpts = []
    for reference in sorted(identities):
        if not re.fullmatch(r'trial_\d+', str(reference)) or int(reference[6:]) >= int(trial[6:]):continue
        wanted = explicit.get(reference, set()) | hints
        found = set()
        entries = []
        for path, source, tree, symbols in _snapshot_sources(competition, reference):
            entries.append({'path':path,'sha256':hashlib.sha256(source.encode('utf-8')).hexdigest(),
                            'symbols':sorted(symbols)})
            matches = sorted(wanted & set(symbols))
            found.update(matches)
            # The complete pinned base is already supplied to the code writer.
            if not matches or reference == code_base:continue
            selected = [symbols[name] for name in matches]
            # Avoid repeating methods contained in an already-selected class.
            selected = [node for node in selected if not any(
                parent is not node and parent.lineno <= node.lineno and parent.end_lineno >= node.end_lineno
                for parent in selected)]
            context = [node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign))]
            lines = source.splitlines(keepends=True)
            chunks = []
            for node in sorted(context + selected,key=lambda node:node.lineno):
                start = min([node.lineno] + [item.lineno for item in getattr(node,'decorator_list',[])])
                chunks.append({'start_line':start,'end_line':node.end_lineno,
                               'source':''.join(lines[start-1:node.end_lineno])})
            excerpts.append({'trial_id':reference,'path':path,'sha256':entries[-1]['sha256'],
                             'matched_symbols':matches,'chunks':chunks,
                             'authority':'saved_source_only_not_runtime_measurement'})
        catalog[reference] = {'files':entries,'missing_symbols':sorted(wanted-found),
                              'pinned_base_supplied_separately':reference==code_base}
        missing = explicit.get(reference,set()) - found
        if missing:issues.append('Historical source unavailable: ' + reference + ': ' + ', '.join(sorted(missing)))
    if sum(len(chunk['source'] or '') for entry in excerpts for chunk in entry['chunks']) > MAX_REFERENCE_CHARS:
        issues.append('Historical source requirements exceed context budget; select narrower symbols')
        excerpts = []  # No truncated source presented as complete evidence.
    if isinstance(required,list) and 'historical_source_inspection' in required and not any(
            entry['files'] for entry in catalog.values()):
        issues.append('Historical source inspection requested but no snapshot is available')
    return {'status':'blocked' if issues else 'ready','issues':issues,'catalog':catalog,
            'excerpts':excerpts,'capabilities':list(CAPABILITIES),
            'verification_timing':{'source_review':'before_editing_from_attached_source',
                                   'runtime_comparison':'implement_in_pipeline_before_full_training'},
            'authority':'Read-only same-experiment saved snapshots. Code values and candidate names are not measured execution values. Missing source stays unknown. No interactive local filesystem or shell tools are available to the writer.'}
