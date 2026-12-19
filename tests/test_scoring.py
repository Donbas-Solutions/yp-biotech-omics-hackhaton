"""The scoring replica must reproduce the leaflet's properties (and its invariances)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ires_screen.constants import KAPPA, LOG2_COLS, R_LO
from ires_screen.scoring import constant_baseline_rmse, score


@pytest.fixture
def truth() -> np.ndarray:
    """(300, 3) log2 truth: ~25 % actives per cell type, inactives on a low background."""
    rng = np.random.default_rng(1)
    n = 300
    active = rng.random((n, 3)) < 0.25
    active[:, 1] = active[:, 0] | (rng.random(n) < 0.05)  # tcell correlates with mtubes
    y = np.where(active, rng.normal(1.0, 0.4, (n, 3)).clip(0.05, None), rng.normal(-3, 0.3, (n, 3)))
    y[:, 2] = np.where(
        rng.random(n) < 0.5,
        rng.normal(0.4, 0.3, n).clip(0.02, None),
        rng.normal(-0.3, 0.3, n).clip(None, -0.02),
    )
    return y


def test_r_lo_matches_leaflet():
    assert pytest.approx(0.1247, abs=5e-4) == R_LO


def test_perfect_prediction_scores_75(truth):
    report = score(truth, truth)
    assert report.total == pytest.approx(75.0)
    assert (report.s1, report.s2, report.s3, report.s4) == pytest.approx((21, 18, 15, 21))


def test_constant_predictor_scores_zero(truth):
    r_hi = constant_baseline_rmse(truth)
    const = np.tile([np.mean(truth[truth[:, j] > 0, j]) for j in range(3)], (len(truth), 1))
    report = score(truth, const, r_hi)
    assert report.s1 == pytest.approx(0.0, abs=1e-9)
    assert report.s2 == 0.0
    assert report.s3 == pytest.approx(0.0, abs=1e-9)
    assert report.s4 == 0.0


def test_s1_s2_invariant_to_monotone_transform_per_cell(truth):
    rng = np.random.default_rng(2)
    pred = truth + rng.normal(0, 0.8, truth.shape)
    warped = np.column_stack([np.exp(pred[:, 0]), pred[:, 1] ** 3, np.arctan(pred[:, 2])])
    a, b = score(truth, pred), score(truth, warped)
    assert a.s1 == pytest.approx(b.s1)
    assert a.s2 == pytest.approx(b.s2)


def test_common_slope_affine_map_preserves_s1_s2_s4(truth):
    """The property the calibrator relies on: per-cell intercepts + ONE shared slope."""
    rng = np.random.default_rng(3)
    pred = truth + rng.normal(0, 0.8, truth.shape)
    mapped = 0.3 * pred + np.array([0.9, -0.4, 2.0])
    a, b = score(truth, pred), score(truth, mapped)
    assert a.s1 == pytest.approx(b.s1)
    assert a.s2 == pytest.approx(b.s2)
    assert a.s4 == pytest.approx(b.s4)


def test_per_cell_slopes_break_s4(truth):
    rng = np.random.default_rng(4)
    pred = truth + rng.normal(0, 0.8, truth.shape)
    mapped = pred * np.array([0.3, 1.0, 1.0])
    assert score(truth, pred).s4 != pytest.approx(score(truth, mapped).s4)


def test_nan_truth_is_masked_per_cell(truth):
    y = truth.copy()
    y[:40, 2] = np.nan
    pred = truth + np.random.default_rng(5).normal(0, 0.5, truth.shape)
    report = score(y, pred)
    assert np.isfinite(report.total)
    assert report.cells["hepa"].prevalence == pytest.approx(np.mean(y[40:, 2] > 0))


def test_shape_mismatch_raises(truth):
    with pytest.raises(ValueError):
        score(truth, truth[:, :2])


@pytest.mark.data
def test_kappa_and_activity_definition_match_training_data(real_train_path):
    df = pd.read_csv(real_train_path, sep="\t")
    for cell, col in zip(("mtubes", "tcell", "hepa"), LOG2_COLS, strict=True):
        m = df[col].notna()
        active = df.loc[m, col] > 0
        assert (active == df.loc[m, f"active_{cell}"].astype(bool)).all(), "active != log2 > 0"
        assert df.loc[m & (df[col] > 0), col].mean() == pytest.approx(KAPPA[cell], abs=2e-3)
