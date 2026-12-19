from __future__ import annotations

import numpy as np
import pytest

from ires_screen.cv import activity_pattern, make_folds
from ires_screen.data import log2_targets


def test_no_cluster_is_split_across_train_and_test(synthetic_df):
    Y = log2_targets(synthetic_df)
    groups = synthetic_df["cluster"].to_numpy()
    folds = make_folds(Y, groups, 4, seed=0, family=synthetic_df["family"].to_numpy())
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(groups[te])
        assert set(tr).isdisjoint(te)


def test_every_row_is_tested_exactly_once(synthetic_df):
    Y = log2_targets(synthetic_df)
    folds = make_folds(Y, synthetic_df["cluster"].to_numpy(), 5, seed=0)
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(len(synthetic_df)))


def test_folds_are_deterministic_and_seed_dependent(synthetic_df):
    Y = log2_targets(synthetic_df)
    g = synthetic_df["cluster"].to_numpy()
    a = make_folds(Y, g, 4, seed=1)
    b = make_folds(Y, g, 4, seed=1)
    c = make_folds(Y, g, 4, seed=2)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b, strict=True))
    assert any(len(x[1]) != len(y[1]) or (x[1] != y[1]).any() for x, y in zip(a, c, strict=True))


def test_activity_pattern_bitmask_and_nan():
    Y = np.array([[1, -1, -1], [-1, 1, 1], [1, 1, np.nan], [-1, -1, -1]], dtype=float)
    assert activity_pattern(Y).tolist() == [1, 6, 3, 0]


def test_nested_partition_requires_enough_groups():
    with pytest.raises(ValueError, match="distinct clusters"):
        make_folds(np.zeros((10, 3)), np.arange(10) % 2, 3, seed=42)
