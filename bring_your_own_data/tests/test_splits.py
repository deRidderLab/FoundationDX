from __future__ import annotations

import numpy as np
import pytest

from foundationdx_byod.splits import assert_no_group_overlap, make_folds, validate_folds


@pytest.mark.parametrize(
    ("task", "kwargs"),
    [
        ("binary", {"target": np.tile([0, 1], 12)}),
        ("multiclass", {"target": np.tile([0, 1, 2], 8)}),
        ("regression", {"target": np.linspace(0, 1, 24)}),
        ("survival", {"event": np.tile([0, 1], 12)}),
    ],
)
def test_non_group_folds_are_complete_and_deterministic(task: str, kwargs: dict) -> None:
    first = make_folds(task=task, n_splits=3, seed=17, **kwargs)
    second = make_folds(task=task, n_splits=3, seed=17, **kwargs)
    validate_folds(first, 24)
    assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(first, second))


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression", "survival"])
def test_group_aware_folds_have_zero_overlap(task: str) -> None:
    # Six groups, each containing all required class/event strata.
    groups = np.repeat([f"G{index}" for index in range(6)], 6)
    kwargs = {}
    if task == "binary":
        kwargs["target"] = np.tile([0, 1, 0, 1, 0, 1], 6)
    elif task == "multiclass":
        kwargs["target"] = np.tile([0, 1, 2, 0, 1, 2], 6)
    elif task == "survival":
        kwargs["event"] = np.tile([0, 1, 0, 1, 0, 1], 6)
    else:
        kwargs["target"] = np.linspace(0, 1, len(groups))
    folds = make_folds(task=task, n_splits=3, seed=23, groups=groups, **kwargs)
    validate_folds(folds, len(groups), groups=groups)
    assert_no_group_overlap(folds, groups)
    for train, test in folds:
        assert set(groups[train]).isdisjoint(groups[test])


def test_split_preflight_fails_on_infeasible_inputs() -> None:
    with pytest.raises(ValueError, match="Too few rows per stratum"):
        make_folds(task="binary", target=[0, 0, 0, 1], n_splits=3, seed=0)
    with pytest.raises(ValueError, match="unique groups"):
        make_folds(
            task="regression",
            target=np.arange(6),
            groups=["A", "A", "A", "B", "B", "B"],
            n_splits=3,
            seed=0,
        )


def test_overlap_assertion_detects_bad_external_fold() -> None:
    groups = np.array(["A", "A", "B", "B"])
    bad = [(np.array([0, 2]), np.array([1, 3]))]
    with pytest.raises(AssertionError, match="group overlap"):
        assert_no_group_overlap(bad, groups)

