"""Scoring, owned by the framework.

The agent cannot reach this module from its trial code, which is the point:
previously the agent wrote the scorer, and a scorer that returns a hardcoded
number, or one that never reads the predictions at all, both look like a
working pipeline from the outside.

Stage 1 ships only metrics that are competition-independent. Competition
metrics arrive in stage 2, registered here at onboarding time -- outside the
trial loop, so a trial can never redefine how it is judged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MetricSpec:
    name: str
    objective: str  # "minimize" or "maximize"
    fn: Callable[[list[dict[str, Any]], list[dict[str, Any]], list[str]], float]


METRICS: dict[str, MetricSpec] = {}


def register(spec: MetricSpec, *, overwrite: bool = False) -> None:
    if spec.name in METRICS and not overwrite:
        raise ValueError(f"metric {spec.name!r} is already registered.")
    if spec.objective not in {"minimize", "maximize"}:
        raise ValueError(f"objective must be 'minimize' or 'maximize', got {spec.objective!r}.")
    METRICS[spec.name] = spec


def resolve(metric: "str | MetricSpec") -> MetricSpec:
    """Accept either a built-in metric's name or an already-resolved spec.

    A competition's own metric is never added to METRICS. That registry is
    process-global, so registering one competition's implementation would
    change how a different competition is scored inside the same run -- two
    competitions whose metric names normalise alike would silently share
    whichever was provisioned last.
    """
    if isinstance(metric, MetricSpec):
        return metric
    spec = METRICS.get(metric)
    if spec is None:
        raise KeyError(f"unknown metric {metric!r}; built in: {sorted(METRICS)}")
    return spec


def compute(
    metric: "str | MetricSpec",
    predictions: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    target_keys: list[str],
) -> float:
    """Score `predictions` against `truths`. Never called from agent code."""
    spec = resolve(metric)
    if len(predictions) != len(truths):
        raise ValueError(f"prediction/truth count mismatch: {len(predictions)} vs {len(truths)}")
    if not predictions:
        raise ValueError("cannot score an empty holdout.")
    return float(spec.fn(predictions, truths, target_keys))


def objective_of(metric: "str | MetricSpec") -> str:
    return resolve(metric).objective


def _pairs(
    predictions: list[dict[str, Any]], truths: list[dict[str, Any]], target_keys: list[str]
) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for predicted, actual in zip(predictions, truths):
        for key in target_keys:
            if key not in predicted:
                raise ValueError(f"prediction is missing target key {key!r}.")
            pairs.append((float(predicted[key]), float(actual[key])))
    return pairs


def _rmse(predictions, truths, target_keys) -> float:
    pairs = _pairs(predictions, truths, target_keys)
    return math.sqrt(sum((p - a) ** 2 for p, a in pairs) / len(pairs))


def _mae(predictions, truths, target_keys) -> float:
    pairs = _pairs(predictions, truths, target_keys)
    return sum(abs(p - a) for p, a in pairs) / len(pairs)


def _rmsle(predictions, truths, target_keys) -> float:
    """Root mean squared logarithmic error, as competitions define it.

    Negative predictions are clamped to zero rather than raising: log1p is
    undefined below -1, and every platform that uses this metric clips instead
    of rejecting the submission. A negative truth is a different matter -- that
    means the labels were misread, so it raises.
    """
    total = 0.0
    count = 0
    for predicted, actual in zip(predictions, truths):
        for key in target_keys:
            if key not in predicted:
                raise ValueError(f"prediction is missing target key {key!r}.")
            truth = float(actual[key])
            if truth < 0:
                raise ValueError(f"rmsle is undefined for a negative truth ({key}={truth}).")
            total += (math.log1p(max(0.0, float(predicted[key]))) - math.log1p(truth)) ** 2
            count += 1
    return math.sqrt(total / count)


def _accuracy(predictions, truths, target_keys) -> float:
    hits = 0
    for predicted, actual in zip(predictions, truths):
        if all(str(predicted.get(key)) == str(actual.get(key)) for key in target_keys):
            hits += 1
    return hits / len(truths)


def _balanced_accuracy(predictions, truths, target_keys) -> float:
    if len(target_keys) != 1:
        raise ValueError('balanced_accuracy requires one target.')
    key = target_keys[0]
    classes = {}
    for predicted, actual in zip(predictions, truths):
        label = str(actual[key])
        hits, total = classes.get(label, (0, 0))
        classes[label] = (hits + (str(predicted[key]) == label), total + 1)
    return sum(hits / total for hits, total in classes.values()) / len(classes)


def _weighted_rmse_score(predictions, truths, target_keys) -> float:
    if len(target_keys) != 1:
        raise ValueError('weighted_rmse_score requires one target.')
    key = target_keys[0]
    error = denominator = 0.0
    for predicted, actual in zip(predictions, truths):
        weight = float(actual['weight'])
        truth, prediction = float(actual[key]), float(predicted[key])
        if not all(math.isfinite(value) for value in (weight, truth, prediction)) or weight < 0:
            raise ValueError('Invalid weighted metric input.')
        error += weight * (truth - prediction) ** 2
        denominator += weight * truth ** 2
    if denominator <= 0:
        raise ValueError('Weighted skill denominator must be positive.')
    return math.sqrt(1.0 - min(max(error / denominator, 0.0), 1.0))


def _roc_auc(predictions, truths, target_keys) -> float:
    """Binary ROC AUC with average ranks for tied prediction scores."""
    if len(target_keys) != 1:
        raise ValueError("roc_auc requires exactly one target key.")

    pairs = _pairs(predictions, truths, target_keys)
    if not pairs:
        raise ValueError("roc_auc requires at least one prediction.")

    labels = sorted({actual for _, actual in pairs})
    if len(labels) != 2:
        raise ValueError("roc_auc requires binary truth labels.")
    negative, positive = labels
    positive_count = sum(actual == positive for _, actual in pairs)
    negative_count = len(pairs) - positive_count

    ranked = sorted(pairs, key=lambda pair: pair[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ranked):
        end = index + 1
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        positive_rank_sum += average_rank * sum(
            actual == positive for _, actual in ranked[index:end]
        )
        index = end

    return (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (
        positive_count * negative_count
    )


def _mean_euclidean_distance(predictions, truths, target_keys) -> float:
    """Mean straight-line error across however many coordinate axes there are.

    Axis-count-agnostic on purpose: target_keys decides the dimensionality, so
    this is not tied to any one competition's coordinate names.
    """
    total = 0.0
    for predicted, actual in zip(predictions, truths):
        squared = 0.0
        for key in target_keys:
            if key not in predicted:
                raise ValueError(f"prediction is missing target key {key!r}.")
            squared += (float(predicted[key]) - float(actual[key])) ** 2
        total += math.sqrt(squared)
    return total / len(truths)


def classification_report(predictions, truths, target_keys, labels) -> dict:
    if len(target_keys) != 1:
        raise ValueError('Classification requires one target key.')
    key = target_keys[0]
    matrix = [[0 for _ in labels] for _ in labels]
    for predicted, actual in zip(predictions, truths):
        try:
            matrix[labels.index(actual[key])][labels.index(predicted[key])] += 1
        except (KeyError, ValueError) as error:
            raise ValueError('Prediction or truth has an undeclared class label.') from error
    classes = {}
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        classes[str(label)] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': support}
    return {'classes': classes, 'labels': labels, 'confusion_matrix': matrix,
            'macro_f1': sum(item['f1'] for item in classes.values()) / len(labels)}


def _macro_f1(predictions, truths, target_keys):
    key = target_keys[0]
    labels = sorted({item[key] for item in truths} | {item[key] for item in predictions})
    return classification_report(predictions, truths, target_keys, labels)['macro_f1']


register(MetricSpec('macro_f1', 'maximize', _macro_f1))
register(MetricSpec("rmse", "minimize", _rmse))
register(MetricSpec("rmsle", "minimize", _rmsle))
register(MetricSpec("mae", "minimize", _mae))
register(MetricSpec("accuracy", "maximize", _accuracy))
register(MetricSpec('balanced_accuracy', 'maximize', _balanced_accuracy))
register(MetricSpec('weighted_rmse_score', 'maximize', _weighted_rmse_score))
register(MetricSpec("roc_auc", "maximize", _roc_auc))
register(MetricSpec("mean_euclidean_distance", "minimize", _mean_euclidean_distance))
