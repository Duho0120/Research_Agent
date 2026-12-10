"""Where a trial's code change landed, relative to what produces predictions.

A score bit-identical to the base trial's has two very different causes, and
telling the planner the wrong one sends the next trial in the wrong direction:

  * The change never executed. 236716's trial_013 added
    `USE_AUG = False` at module level and referenced it nowhere -- a full
    trial, and a real DACON submission from the daily quota, spent on dead
    code.

  * The change executed exactly as planned but could not reach the output.
    trial_014 added a working 2D-jitter augmentation and genuinely augmented
    3,962 of 8,000 training samples; the grid search still selected
    (degree=1, window=5, linear), predict() takes only those parameters, so
    every prediction was identical. Nothing was wrong with the
    implementation -- the selection process is simply saturated.

The existing detector fires on both and reports the first cause, which is
false in the second case and quietly pushes the planner into re-verifying an
implementation that was already correct.

The distinction is decidable from the source: build the call graph of the
functions predict() can reach, and ask where the changed functions sit.
"""

from __future__ import annotations

import ast
from typing import Any


PREDICT_ENTRY = "predict"
FIT_ENTRY = "fit"


def classify_change_scope(base_source: str, new_source: str) -> dict[str, Any]:
    """Locate a trial's code change relative to predict()'s call graph.

    scope is one of:
      unused        -- nothing the entry points can reach changed at all
      fit_only      -- the change is real and runs, but only inside fit();
                       it can reach predictions solely through what fit()
                       returns
      predict_path  -- the change is inside predict() or something it calls
      unknown       -- the source could not be parsed on either side
    """
    base_functions = _function_sources(base_source)
    new_functions = _function_sources(new_source)
    if base_functions is None or new_functions is None:
        return {"scope": "unknown", "changed_functions": [], "reaches_predict": None}

    # Compared on normalized text so a reindent is not read as a change, but
    # the call graph below is built from the raw segments: stripping the
    # indentation off a function body leaves something ast cannot parse, which
    # silently emptied every call set and collapsed the graph to {entry}.
    changed = sorted(
        name
        for name in set(base_functions) | set(new_functions)
        if _normalize(base_functions.get(name, "")) != _normalize(new_functions.get(name, ""))
    )
    predict_reachable = _reachable_from(new_functions, PREDICT_ENTRY)
    fit_reachable = _reachable_from(new_functions, FIT_ENTRY)

    reaches_predict = any(name in predict_reachable for name in changed)
    reaches_fit = any(name in fit_reachable for name in changed)

    if reaches_predict:
        scope = "predict_path"
    elif reaches_fit:
        scope = "fit_only"
    elif changed:
        # Functions changed, but neither entry point can reach any of them.
        scope = "unused"
    else:
        # No function body differs. Whatever changed is module-level -- a
        # constant, an import -- and nothing calls it.
        scope = "unused"
    return {
        "scope": scope,
        "changed_functions": changed,
        "reaches_predict": reaches_predict,
        "reaches_fit": reaches_fit,
    }


def _function_sources(source: str) -> dict[str, str] | None:
    """Every top-level and nested function, by name, as raw source.

    Returns None when the source does not parse -- a caller cannot draw any
    conclusion from a file it could not read.
    """
    try:
        tree = ast.parse(source or "")
    except SyntaxError:
        return None
    sources: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sources[node.name] = ast.get_source_segment(source, node) or ""
    return sources


def _normalize(segment: str) -> str:
    """For comparison only -- never feed this to ast, it destroys indentation."""
    return "\n".join(line.strip() for line in segment.splitlines() if line.strip())


def _dedent_function(segment: str) -> str:
    """Remove the common leading indentation so a nested def parses standalone."""
    lines = segment.splitlines()
    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    if not indents:
        return segment
    common = min(indents)
    return "\n".join(line[common:] if len(line) >= common else line for line in lines)


def _reachable_from(functions: dict[str, str], entry: str) -> set[str]:
    """Names reachable from `entry`, following calls by name.

    Name-based rather than a real resolver: these are single-module trial
    files where a called name and a defined name refer to the same thing.
    """
    if entry not in functions:
        return set()
    reachable = {entry}
    frontier = [entry]
    while frontier:
        current = frontier.pop()
        for name in _called_names(functions.get(current, "")):
            if name in functions and name not in reachable:
                reachable.add(name)
                frontier.append(name)
    return reachable


def _called_names(segment: str) -> set[str]:
    try:
        # A function segment taken from inside a module is itself indented;
        # textwrap-free dedent via ast.parse of the raw text fails on that, so
        # wrap it rather than stripping indentation (which breaks the body).
        tree = ast.parse(_dedent_function(segment))
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names
