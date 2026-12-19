from __future__ import annotations

import numpy as np
import pytest

from ires_screen.calibration import CommonSlopeCalibrator
from ires_screen.config import CalibrationConfig
from ires_screen.scoring import constant_baseline_rmse, score

GRID = CalibrationConfig().slope_grid


@pytest.fixture
def overspread():
    """Truth plus a prediction that exaggerates deviations from the active mean 3x."""
    rng = np.random.default_rng(0)
    n = 600
    y = np.column_stack(
        [
            np.where(
                rng.random(n) < 0.3, rng.normal(m, 0.4, n).clip(0.05), -3.0 + rng.normal(0, 0.1, n)
            )
            for m in (0.9, 1.1, 0.6)
        ]
    )
    act_mean = np.array([y[y[:, j] > 0, j].mean() for j in range(3)])
    pred = act_mean + 3.0 * (y - act_mean) + rng.normal(0, 0.5, y.shape)
    return y, pred


def test_identity_is_a_noop():
    x = np.random.default_rng(0).normal(size=(10, 3))
    assert CommonSlopeCalibrator.identity().transform(x) == pytest.approx(x)


def test_fit_shrinks_overspread_predictions_and_improves_s3(overspread):
    y, pred = overspread
    cal = CommonSlopeCalibrator.fit(pred, y, GRID)
    assert cal.slope < 0.5
    r_hi = constant_baseline_rmse(y)
    before, after = score(y, pred, r_hi), score(y, cal.transform(pred), r_hi)
    assert after.s3 > before.s3


def test_calibration_keeps_s1_s2_s4_exactly(overspread):
    y, pred = overspread
    cal = CommonSlopeCalibrator.fit(pred, y, GRID)
    before, after = score(y, pred), score(y, cal.transform(pred))
    assert after.s1 == pytest.approx(before.s1)
    assert after.s2 == pytest.approx(before.s2)
    assert after.s4 == pytest.approx(before.s4)


def test_intercepts_match_the_mean_of_actives_for_the_chosen_slope(overspread):
    y, pred = overspread
    cal = CommonSlopeCalibrator.fit(pred, y, GRID)
    mapped = cal.transform(pred)
    for j in range(3):
        act = y[:, j] > 0
        assert mapped[act, j].mean() == pytest.approx(y[act, j].mean(), abs=1e-9)


def test_missing_targets_are_ignored():
    rng = np.random.default_rng(1)
    y = rng.normal(0.5, 0.5, (100, 3))
    y[:30, 2] = np.nan
    cal = CommonSlopeCalibrator.fit(y + rng.normal(0, 0.3, y.shape), y, GRID)
    assert np.isfinite(cal.slope) and np.isfinite(cal.intercepts).all()
