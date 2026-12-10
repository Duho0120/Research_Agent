"""The holdout split, owned by the framework.

Under the old model the agent built its own split inside a scoring harness it
also wrote. One trial split off a slice that carried no labels and scored it
anyway; the check that caught it was a text search for the word "train" in the
harness source, which the next trial satisfied without splitting anything.
Here the split is framework code and label presence is a precondition, so an
unlabeled holdout cannot be constructed in the first place.
"""

from __future__ import annotations

import random
import math
from typing import Any

from .contract import ContractViolation, DEFAULT_HOLDOUT_RATIO, DEFAULT_SEED


def split_samples(
    samples: list[dict[str, Any]],
    label_keys: list[str],
    *,
    holdout_ratio: float = DEFAULT_HOLDOUT_RATIO,
    seed: int = DEFAULT_SEED,
    strategy: str = 'random',
    time_key: str | None = None,
    group_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `samples` into (train, holdout), deterministically.

    Deterministic because two trials whose scores are compared must have been
    scored on the same holdout -- otherwise the improvement rules are reading
    noise.
    """
    if not label_keys:
        raise ContractViolation("label_keys() returned nothing; the framework cannot verify a labeled split.")
    if not 0.0 < holdout_ratio < 1.0:
        raise ContractViolation(f"holdout_ratio must be between 0 and 1, got {holdout_ratio!r}.")
    if len(samples) < 2:
        raise ContractViolation(f"need at least 2 train samples to split, got {len(samples)}.")

    missing = _first_sample_missing_labels(samples, label_keys)
    if missing is not None:
        index, absent = missing
        raise ContractViolation(
            f"train sample at index {index} is missing label key(s) {sorted(absent)}; "
            "load_samples('train') must return every key named by label_keys()."
        )

    if strategy == 'predefined':
        if any(sample.get('__split') not in {'train', 'holdout'} for sample in samples):
            raise ContractViolation('Predefined validation requires __split on every sample.')
        train = [sample for sample in samples if sample['__split'] == 'train']
        holdout = [sample for sample in samples if sample['__split'] == 'holdout']
        if not train or not holdout:
            raise ContractViolation('Predefined validation requires nonempty train and holdout sets.')
        if group_key:
            if any(group_key not in sample for sample in samples):
                raise ContractViolation('Every sample must declare its validation group.')
            if {sample[group_key] for sample in train} & {sample[group_key] for sample in holdout}:
                raise ContractViolation('A validation group occurs in both train and holdout.')
        return train, holdout
    if strategy == 'chronological':
        if not time_key or any(time_key not in sample for sample in samples):
            raise ContractViolation('Chronological split requires a time key on every sample.')
        values = [sample[time_key] for sample in samples]
        if any(value is None or isinstance(value, bool) or
               (isinstance(value, (int, float)) and not math.isfinite(value)) for value in values):
            raise ContractViolation('Invalid chronological time value.')
        try:
            times = sorted(set(values))
        except (TypeError, ValueError) as error:
            raise ContractViolation('Chronological times must be comparable scalar values.') from error
        if len(times) < 2:
            raise ContractViolation('Chronological validation needs at least two time groups.')
        held_times = min(len(times)-1, max(1, round(len(times)*holdout_ratio)))
        cutoff = times[-held_times]
        return ([sample for sample in samples if sample[time_key] < cutoff],
                [sample for sample in samples if sample[time_key] >= cutoff])
    if strategy != 'random':
        raise ContractViolation(f'Unknown split strategy: {strategy}')
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    # At least one sample on each side, however small the dataset or ratio.
    holdout_size = min(len(samples) - 1, max(1, round(len(samples) * holdout_ratio)))
    holdout_index = set(order[:holdout_size])

    holdout = [samples[i] for i in range(len(samples)) if i in holdout_index]
    train = [samples[i] for i in range(len(samples)) if i not in holdout_index]
    return train, holdout


def _first_sample_missing_labels(
    samples: list[dict[str, Any]], label_keys: list[str]
) -> tuple[int, set[str]] | None:
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ContractViolation(
                f"load_samples() returned a {type(sample).__name__} at index {index}; every sample must be a dict."
            )
        absent = {key for key in label_keys if key not in sample}
        if absent:
            return index, absent
    return None
