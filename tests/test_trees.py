"""Tree-head package: shared constants (no second copy), fold strata and the heads on toy data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import ires_screen.trees as trees_package
from ires_screen.config import TreesConfig
from ires_screen.constants import LOG2_CLIP, R_LO
from ires_screen.cv import activity_pattern, make_folds
from ires_screen.trees import model as tm
from ires_screen.trees.data import FeatureSet

TINY = TreesConfig(n_seeds=2, inner_folds=3, hgb_max_iter=15, rf_n_estimators=10)


def _toy(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = np.column_stack([X[:, 0] * 1.5 - 0.5, X[:, 1] - 1.0, X[:, 2] * 0.8 - 0.3]) + rng.normal(
        0, 0.2, (n, 3)
    )
    y[rng.random(n) < 0.1, 2] = np.nan
    return X, y


def test_no_second_copy_of_the_leaflet_numbers():
    literals = ("0.4911", "0.6976", "0.3858", "0.8518", "1.0658", "0.6422", "0.1247")
    for path in Path(trees_package.__file__).parent.glob("*.py"):
        text = path.read_text()
        for literal in literals:
            assert literal not in text, f"{literal} is hard-coded in {path.name}"


def test_defaults_match_the_original_head_settings():
    cfg = TreesConfig()
    assert (cfg.hgb_max_iter, cfg.hgb_max_depth, cfg.hgb_min_samples_leaf) == (200, 6, 10)
    assert (cfg.hgb_learning_rate, cfg.hgb_l2_regularization, cfg.hgb_max_features) == (
        0.04,
        2.0,
        0.5,
    )
    assert (cfg.rf_n_estimators, cfg.rf_min_samples_leaf, cfg.rf_max_features) == (300, 3, 0.33)
    assert (cfg.n_seeds, cfg.inner_folds, cfg.clip_low) == (3, 4, -1.0)
    assert (cfg.weight_full, cfg.weight_clip) == (0.5, 0.5)


def test_strata_group_rows_by_joint_activity_with_missing_as_its_own_class():
    y = np.array([[1.0, -1.0], [2.0, -2.0], [-1.0, 1.0], [np.nan, 1.0], [np.nan, 0.5]])
    labels = tm.strata(y)
    assert labels[0] == labels[1] and labels[3] == labels[4]
    assert len({labels[0], labels[2], labels[3]}) == 3


def test_strata_agree_with_the_shared_activity_pattern_when_nothing_is_missing():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(200, 3))
    a, b = tm.strata(y), activity_pattern(y)
    assert len(set(zip(a, b, strict=True))) == len(set(a)) == len(set(b))


def test_inner_folds_never_split_a_cluster():
    _, y = _toy(150)
    groups = np.arange(150) // 3
    for tr, te in make_folds(y, groups, 4, 42, labels=tm.strata(y)):
        assert set(groups[tr]).isdisjoint(groups[te])


def test_heads_shapes_and_blend_is_z_scored():
    X, y = _toy()
    hs = tm.fit_heads(X, y, None, TINY, seed=3, use_shared=False)
    raw = tm.predict_heads(hs, X, None)
    assert set(raw) == {"hgb_full", "hgb_clip", "rf_full", "rf_clip"}
    assert all(v.shape == (len(X), 3) for v in raw.values())
    stats = tm.head_stats(raw)
    u = tm.blend(raw, stats, {"full": 0.5, "clip": 0.5})
    assert u.shape == (len(X), 3)
    assert np.allclose(u.mean(axis=0), 0, atol=0.3)


def test_clip_heads_never_predict_below_the_floor_by_much():
    X, y = _toy()
    hs = tm.fit_heads(X, y, None, TINY, seed=0, use_shared=False)
    raw = tm.predict_heads(hs, X, None)
    assert raw["hgb_clip"].min() >= TINY.clip_low - 0.5


def test_to_log2_is_affine_and_clipped():
    u = np.array([[0.0, 1.0, -1.0], [10.0, 10.0, 10.0], [-50.0, -50.0, -50.0]])
    kappa, sd = np.array([0.8, 0.9, 0.7]), np.array([2.0, 2.0, 2.0])
    out = tm.to_log2(u, kappa, sd, 0.2, np.zeros(3))
    assert np.allclose(out[0], kappa + 0.2 * sd * u[0])
    assert out.min() >= LOG2_CLIP[0] and out.max() <= LOG2_CLIP[1]


def test_choose_beta_shrinks_a_noisy_predictor():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.1, 2.0, (200, 3))
    kappa, sd = y.mean(axis=0), np.full(3, 1.5)
    u = (y - y.mean(0)) / y.std(0) + rng.normal(0, 3.0, y.shape)
    beta = tm.choose_beta(u, y, kappa, sd, np.zeros(3))
    assert 0.0 < beta < 0.25
    assert R_LO > 0


def test_model_fit_predict_roundtrip_on_synthetic_features(synthetic_df, tmp_path):
    frame = synthetic_df.reset_index(drop=True)
    rng = np.random.default_rng(0)
    hand = pd.DataFrame(rng.normal(size=(len(frame), 5)), columns=list("abcde"))
    hand["a"] += frame["log2_mtubes"].to_numpy()
    fs = FeatureSet(frame["sequence"].tolist(), hand, {})
    model = tm.IRESModel(seed=1, use_shared=False, config=TINY).fit(frame, fs=fs)
    assert model.oof_log2_.shape == (len(frame), 3)
    pred = model.predict_log2(fs)
    assert np.isfinite(pred).all() and pred.shape == (len(frame), 3)
    path = tmp_path / "trees.joblib"
    model.save(path)
    again = tm.IRESModel.load(path)
    assert np.allclose(again.predict_log2(fs), pred)
