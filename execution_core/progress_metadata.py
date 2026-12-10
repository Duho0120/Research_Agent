"""Small, deterministic descriptions of evidence; never execute user code."""
import ast
import re


def clean_label_names(names):
    result = {}
    for key, value in (names or {}).items():
        # Older profiles accidentally included the introductory sentence in
        # the first numeric key, and the sentence-ending period in the name.
        match = re.search(r'(?:^|\s)(-?\d+)$', str(key).strip())
        key = match[1] if match else str(key).strip()
        result[key] = str(value).strip().rstrip('.。')
    return result


def label_names_from_text(text):
    # Explicit mappings only. Ordinary mentions of class names imply nothing.
    pairs = re.findall(r'(?:^|[,;\n])\s*([\w-]+)\s*[=:]\s*([^,;\n]+)', text or '')
    numeric = re.findall(r'(?<![\w.])(-?\d+)\s*[=:]\s*([^,;\n]+)', text or '')
    return clean_label_names(dict(pairs+numeric))


def feature_summary(features):
    if not isinstance(features, (list, tuple)):
        return '입력 특성 ' + str(features)[:160]
    if not features:
        return '입력 특성 0개'
    groups = {}
    for feature in features:
        match = re.fullmatch(r'(.+)_(x|y|conf)', str(feature))
        if not match:
            return f'입력 특성 {len(features):,}개'
        groups.setdefault(match[1], set()).add(match[2])
    # Recognize a complete coordinate/confidence schema, not a patient model
    # or a fixed joint count. No guesses about what the landmarks represent.
    if all(parts == {'x', 'y', 'conf'} for parts in groups.values()) and len(features) == len(groups)*3:
        return f'좌표 지점 {len(groups):,}개 × 좌표(x, y)·신뢰도, 총 {len(features):,}개 특성'
    return f'입력 특성 {len(features):,}개'


def model_names_from_source(source):
    tree = ast.parse(source)
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    names = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name != 'fit':
            continue
        for node in ast.walk(function):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(target, ast.Name) and target.id in {'model','clf','classifier','regressor','estimator'} for target in targets):
                continue
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in {'to', 'cpu', 'cuda'}:
                value = value.func.value
            if isinstance(value, ast.Call):
                name = value.func.id if isinstance(value.func, ast.Name) else value.func.attr if isinstance(value.func, ast.Attribute) else None
                if name in classes or name in aliases:
                    name = aliases.get(name, name)
                    if name not in names:
                        names.append(name)
    return names
