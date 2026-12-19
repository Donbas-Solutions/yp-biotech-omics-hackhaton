from __future__ import annotations

import warnings

import numpy as np
import pytest

from ires_screen.config import PoolConfig
from ires_screen.data import log2_targets
from ires_screen.models.pools import NeighbourVotes, PoolModel, discover_pools
from ires_screen.models.stack import pool_features


def _prepare(df):
    seqs = df["sequence"].tolist()
    return seqs, pool_features(seqs), log2_targets(df), df["cluster"].to_numpy()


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


def test_pool_model_generalises_to_unseen_sequences(synthetic_df):
    train, test = synthetic_df.iloc[:160], synthetic_df.iloc[160:]  # clusters never straddle
    seqs, X, Y, groups = _prepare(train)
    model = PoolModel(PoolConfig(max_iter=40), seed=0).fit(seqs, X, Y, groups)
    assert model.n_pools_ == 3
    t_seqs, t_X, t_Y, _ = _prepare(test)
    inactive = t_Y[:, 0] < -1.5
    expected = model.expected_offsets(t_seqs, t_X)
    assert np.abs(expected[inactive, 0] - t_Y[inactive, 0]).mean() < 0.2


def test_pool_model_works_without_neighbour_votes(synthetic_df):
    seqs, X, Y, groups = _prepare(synthetic_df)
    cfg = PoolConfig(max_iter=40, use_neighbour_votes=False)
    model = PoolModel(cfg, seed=0).fit(seqs, X, Y, groups)
    assert model.votes_ is None
    assert model.expected_offsets(seqs[:5], X[:5]).shape == (5, 3)


def test_pool_model_degrades_to_a_constant_without_pools():
    rng = np.random.default_rng(0)
    seqs = ["ACGTTGCA" * 5] * 30
    X = rng.normal(size=(30, 5))
    Y = rng.normal(2.0, 0.1, (30, 3))  # everything active: nothing to discover
    model = PoolModel(PoolConfig(), seed=0).fit(seqs, X, Y, np.arange(30))
    out = model.expected_offsets(seqs, X)
    assert out.shape == (30, 3)
    assert out == pytest.approx(np.tile(out[0], (30, 1)))


def test_healthy_fit_raises_no_warning(synthetic_df):
    seqs, X, Y, groups = _prepare(synthetic_df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = PoolModel(PoolConfig(max_iter=40), seed=0).fit(seqs, X, Y, groups)
    assert model.train_accuracy_ > 0.9


def test_collapsed_fit_is_reported_loudly_but_still_usable(synthetic_df):
    seqs, X, Y, groups = _prepare(synthetic_df)
    cfg = PoolConfig(max_iter=20, min_train_accuracy=1.01)  # unreachable: forces the retry path
    with pytest.warns(UserWarning, match="pool classifier fit looks collapsed"):
        model = PoolModel(cfg, seed=0).fit(seqs, X, Y, groups)
    assert model.expected_offsets(seqs[:4], X[:4]).shape == (4, 3)


def test_votes_ignore_the_queries_own_cluster():
    a = "ACGT" * 50
    b = "ACGTAGGC" * 25  # shares 4-mers with `a`, so it gets a non-zero vote
    votes = NeighbourVotes(k=4, power=3.0).fit(
        [a, a, b], labels=np.array([0, 1, 1]), groups=np.array([0, 0, 1]), classes=np.array([0, 1])
    )
    unseen = votes.transform([a])  # a new sequence: both identical references vote
    training = votes.transform([a], groups=[0])  # training row of cluster 0: own cluster ignored
    assert unseen.shape == (1, 4)  # 2 votes + best similarity + mean of top similarities
    assert unseen[0, 0] > 0.3
    assert training[0, :2] == pytest.approx([0.0, 1.0])  # only `b` (class 1) is left to vote
    assert unseen[0, 2] == pytest.approx(1.0)  # an identical reference exists
    assert training[0, 2] < 1.0  # ... but not once its own cluster is excluded


def test_votes_for_sequences_without_valid_kmers_are_zero():
    votes = NeighbourVotes(k=4, power=3.0).fit(
        ["ACGT" * 20, "TTGCAAGG" * 10], np.array([0, 1]), np.array([0, 1]), np.array([0, 1])
    )
    out = votes.transform(["NNNNNNNN"])
    assert np.isfinite(out).all()
    assert out == pytest.approx(np.zeros((1, 4)))
