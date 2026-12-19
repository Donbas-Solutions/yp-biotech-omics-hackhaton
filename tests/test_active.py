"""The actives-only head and the out-of-fold blend weight."""

from __future__ import annotations

import numpy as np

from ires_screen.calibration import CommonSlopeCalibrator
from ires_screen.config import ActiveHeadConfig, Config
from ires_screen.data import log2_targets
from ires_screen.fusion import ActiveFusion
from ires_screen.models.active import ActiveHead


def test_head_is_trained_on_actives_only(synthetic_df):
    seqs, Y = synthetic_df["sequence"].tolist(), log2_targets(synthetic_df)
    head = ActiveHead(ActiveHeadConfig(min_actives=5)).fit(seqs, Y)
    pred = head.predict(seqs[:25])
    assert pred.shape == (25, 3) and np.isfinite(pred).all()
    actives = Y[np.isfinite(Y[:, 0]) & (Y[:, 0] > 0), 0]
    # actives-only targets: predictions live in the range of true active values, not the inactives'
    assert pred[:, 0].min() > actives.min() - 3 * actives.std()


def test_cell_with_too_few_actives_falls_back_to_a_constant(synthetic_df):
    seqs, Y = synthetic_df["sequence"].tolist(), log2_targets(synthetic_df).copy()
    Y[:, 2] = -3.0
    Y[:2, 2] = 1.0
    head = ActiveHead(ActiveHeadConfig(min_actives=10)).fit(seqs, Y)
    assert head.models_[2] is None
    assert np.allclose(head.predict(seqs[:5])[:, 2], 1.0)


def test_identity_and_zero_weight_leave_the_prediction_unchanged():
    base = np.random.default_rng(0).normal(size=(30, 3))
    assert np.array_equal(ActiveFusion.identity().transform(base, base * 2), base)
    assert np.array_equal(ActiveFusion(0.0).transform(base, None), base)


def test_blend_keeps_the_scale_of_the_main_prediction():
    rng = np.random.default_rng(1)
    base, active = rng.normal(2.0, 3.0, (400, 3)), rng.normal(0.5, 0.1, (400, 3))
    fusion = ActiveFusion(
        0.2,
        tuple(base.mean(0)),
        tuple(base.std(0)),
        tuple(active.mean(0)),
        tuple(active.std(0)),
    )
    fused = fusion.transform(base, active)
    assert np.allclose(fused.mean(0), base.mean(0), atol=0.3)
    assert np.all(np.abs(fused.std(0) / base.std(0) - 1) < 0.1)


def _toy_targets(n: int = 600) -> np.ndarray:
    rng = np.random.default_rng(3)
    Y = rng.normal(-3.0, 1.0, (n, 3))
    act = rng.random((n, 3)) < 0.3
    Y[act] = rng.uniform(0.2, 2.0, act.sum())
    return Y


def test_weight_stays_zero_when_the_head_adds_nothing():
    Y = _toy_targets()
    base = Y + np.random.default_rng(4).normal(0, 1.0, Y.shape)
    fusion = ActiveFusion.fit(base, base.copy(), Y, (0.0, 0.1, 0.3), (0.2, 0.5, 1.0), 0.1)
    assert fusion.weight == 0.0  # identical ranking: no gain, so no blend


def test_weight_is_positive_when_the_head_carries_the_missing_signal():
    Y = _toy_targets()
    base = Y + np.random.default_rng(5).normal(0, 2.5, Y.shape)
    fusion = ActiveFusion.fit(base, Y.copy(), Y, (0.0, 0.1, 0.3, 1.0), (0.2, 0.5, 1.0), 0.1)
    assert fusion.weight > 0.0
    cal = CommonSlopeCalibrator.fit(fusion.transform(base, Y), Y, (0.2, 0.5, 1.0))
    assert np.isfinite(cal.slope)


def test_default_config_enables_both_changes():
    cfg = Config()
    assert cfg.active.enabled and cfg.pools.use_motif
    assert 0.0 in cfg.active.weight_grid
