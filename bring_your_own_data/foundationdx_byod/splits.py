"""Deterministic, task-aware cross-validation split construction."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold


TASKS = {"binary", "multiclass", "regression", "survival"}


def _vector(values: Sequence[Any] | None, name: str, *, dtype: Any = None) -> np.ndarray:
    if values is None:
        raise ValueError(f"{name} is required")
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _integer_vector(values: Sequence[Any] | None, name: str) -> np.ndarray:
    numeric = _vector(values, name, dtype=float)
    rounded = np.rint(numeric)
    if not np.array_equal(numeric, rounded):
        raise ValueError(f"{name} must contain integer values")
    return rounded.astype(np.int64)


def _group_vector(groups: Sequence[Any] | None, n_samples: int) -> np.ndarray | None:
    if groups is None:
        return None
    array = np.asarray(groups, dtype=object).reshape(-1)
    if len(array) != int(n_samples):
        raise ValueError("groups do not align with samples")
    normalized = np.asarray([str(value).strip() for value in array], dtype=str)
    invalid = np.isin(np.char.lower(normalized), ["", "nan", "none", "<na>"])
    if invalid.any():
        raise ValueError("groups contain missing or empty values")
    return normalized


def assert_no_group_overlap(
    folds: Sequence[tuple[np.ndarray, np.ndarray]], groups: Sequence[Any]
) -> None:
    group_array = _group_vector(groups, len(groups))
    assert group_array is not None
    for fold_index, (train_index, test_index) in enumerate(folds, start=1):
        overlap = set(group_array[np.asarray(train_index, dtype=int)]).intersection(
            group_array[np.asarray(test_index, dtype=int)]
        )
        if overlap:
            raise AssertionError(f"Fold {fold_index} has train/test group overlap: {sorted(overlap)[:10]}")


def validate_folds(
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    n_samples: int,
    *,
    groups: Sequence[Any] | None = None,
) -> None:
    if not folds:
        raise ValueError("No folds were generated")
    test_counts = np.zeros(int(n_samples), dtype=int)
    universe = set(range(int(n_samples)))
    for fold_index, (train_index, test_index) in enumerate(folds, start=1):
        train = np.asarray(train_index, dtype=int).reshape(-1)
        test = np.asarray(test_index, dtype=int).reshape(-1)
        if train.size == 0 or test.size == 0:
            raise ValueError(f"Fold {fold_index} has an empty partition")
        if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
            raise ValueError(f"Fold {fold_index} contains duplicate row indices")
        if set(train).intersection(test):
            raise ValueError(f"Fold {fold_index} has train/test row overlap")
        if set(train).union(test) != universe:
            raise ValueError(f"Fold {fold_index} is not a complete row partition")
        test_counts[test] += 1
    if not np.all(test_counts == 1):
        raise ValueError("Cross-validation test partitions must cover every row exactly once")
    if groups is not None:
        assert_no_group_overlap(folds, groups)


def _validate_partition_labels(
    folds: Sequence[tuple[np.ndarray, np.ndarray]], labels: np.ndarray, *, task: str
) -> None:
    expected = set(np.unique(labels).tolist())
    for fold_index, (train_index, test_index) in enumerate(folds, start=1):
        train_labels = set(np.unique(labels[train_index]).tolist())
        test_labels = set(np.unique(labels[test_index]).tolist())
        if train_labels != expected or test_labels != expected:
            noun = "event statuses" if task == "survival" else "classes"
            raise ValueError(
                f"Fold {fold_index} does not contain all {noun} in both partitions: "
                f"expected={sorted(expected)} train={sorted(train_labels)} test={sorted(test_labels)}"
            )


def make_folds(
    *,
    task: str,
    n_splits: int,
    seed: int,
    target: Sequence[Any] | None = None,
    event: Sequence[int] | None = None,
    groups: Sequence[Any] | None = None,
    n_samples: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build one complete set of task-appropriate train/test folds.

    Binary/multiclass tasks stratify on the encoded target, survival stratifies
    on event status, and regression uses ordinary K-fold splitting.  Supplying
    groups switches to group-aware equivalents and every result is audited for
    zero group overlap.
    """

    task = str(task).strip().lower()
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {sorted(TASKS)}")
    if int(n_splits) < 2:
        raise ValueError("n_splits must be at least two")

    stratification: np.ndarray | None
    if task in {"binary", "multiclass"}:
        stratification = _vector(target, "classification target")
        if task == "binary" and not set(np.unique(stratification).tolist()).issubset({0, 1}):
            raise ValueError("Binary targets must contain only 0 and 1")
        if np.unique(stratification).size < 2:
            raise ValueError("Classification splitting requires at least two classes")
        inferred_n = len(stratification)
    elif task == "survival":
        stratification = _integer_vector(event, "survival event")
        if set(np.unique(stratification).tolist()) != {0, 1}:
            raise ValueError("Survival splitting requires both event and censored rows")
        inferred_n = len(stratification)
    else:
        stratification = None
        if target is not None:
            regression_target = _vector(target, "regression target", dtype=float)
            inferred_n = len(regression_target)
        elif n_samples is not None:
            inferred_n = int(n_samples)
        else:
            raise ValueError("Regression splitting requires target or n_samples")

    if n_samples is not None and int(n_samples) != inferred_n:
        raise ValueError("n_samples disagrees with the supplied outcomes")
    if inferred_n < int(n_splits):
        raise ValueError("n_splits exceeds the number of samples")
    group_array = _group_vector(groups, inferred_n)
    indices = np.arange(inferred_n)

    if group_array is None:
        if stratification is None:
            splitter = KFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
            raw_folds = splitter.split(indices)
        else:
            counts = {value: int(np.sum(stratification == value)) for value in np.unique(stratification)}
            if min(counts.values()) < int(n_splits):
                raise ValueError(f"Too few rows per stratum for {n_splits} folds: {counts}")
            splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
            raw_folds = splitter.split(indices, stratification)
    else:
        unique_groups = np.unique(group_array)
        if len(unique_groups) < int(n_splits):
            raise ValueError("n_splits exceeds the number of unique groups")
        if stratification is None:
            # GroupKFold is deterministic.  Older supported sklearn releases do
            # not provide its shuffle/random_state arguments.
            splitter = GroupKFold(n_splits=int(n_splits))
            raw_folds = splitter.split(indices, groups=group_array)
        else:
            splitter = StratifiedGroupKFold(
                n_splits=int(n_splits),
                shuffle=True,
                random_state=int(seed),
            )
            raw_folds = splitter.split(indices, stratification, groups=group_array)

    folds = [
        (np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64))
        for train, test in raw_folds
    ]
    validate_folds(folds, inferred_n, groups=group_array)
    if stratification is not None:
        _validate_partition_labels(folds, stratification, task=task)
    return folds


def make_outer_folds(**kwargs: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    return make_folds(**kwargs)


def make_inner_folds(**kwargs: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    return make_folds(**kwargs)


build_folds = make_folds
