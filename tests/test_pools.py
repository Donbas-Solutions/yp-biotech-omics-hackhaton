from __future__ import annotations

import numpy as np
import pytest

from ires_screen.config import PoolConfig
from ires_screen.data import log2_targets
from ires_screen.models.pools import PoolModel, discover_pools
from ires_screen.models.stack import pool_features


def test_discover_pools_finds_the_three_background_levels(synthetic_df):
    Y = log2_targets(synthetic_df)
    labels = discover_pools(Y, PoolConfig())
    found = np.unique(labels[labels >= 0])
    assert len(found) == 3
    active = Y[:, 0] > 0
    assert (labels[active] == -1).all()  # actives never belong to a background pool


def test_discover_pools_handles_no_inactive_rows():
    Y = np.full((10, 3), 1.0)
    assert (discover_pools(Y, PoolConfig()) == -1).all()


def test_pool_model_recovers_the_length_determined_offsets(synthetic_df):
    seqs = synthetic_df["sequence"].tolist()
    Y = log2_targets(synthetic_df)
    X = pool_features(seqs)
    model = PoolModel(PoolConfig(max_iter=40), seed=0).fit(X, Y)
    assert model.n_pools_ == 3
    inactive = Y[:, 0] < -1.5
    expected = model.expected_offsets(X)
    assert np.abs(expected[inactive, 0] - Y[inactive, 0]).mean() < 0.15


def test_pool_model_degrades_to_a_constant_without_pools():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5))
    Y = rng.normal(2.0, 0.1, (30, 3))  # everything active: nothing to discover
    model = PoolModel(PoolConfig(), seed=0).fit(X, Y)
    out = model.expected_offsets(X)
    assert out.shape == (30, 3)
    assert out == pytest.approx(np.tile(out[0], (30, 1)))
