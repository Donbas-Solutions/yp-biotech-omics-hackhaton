"""Blend of the main prediction with the actives-only head, with the weight chosen out-of-fold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ires_screen.calibration import CommonSlopeCalibrator
from ires_screen.scoring import score

_CELLS = 3


@dataclass(frozen=True)
class ActiveFusion:
    """``(z(base) + weight * z(active)) * sd(base) + mean(base)`` per cell type.

    Standardisation uses out-of-fold statistics, so the blend keeps the scale of the main
    prediction (the calibrator and the cross-cell comparison in S4 see the same units as before).
    ``weight == 0`` returns the main prediction unchanged.
    """

    weight: float = 0.0
    base_mean: tuple[float, ...] = (0.0,) * _CELLS
    base_sd: tuple[float, ...] = (1.0,) * _CELLS
    active_mean: tuple[float, ...] = (0.0,) * _CELLS
    active_sd: tuple[float, ...] = (1.0,) * _CELLS

    @classmethod
    def identity(cls) -> ActiveFusion:
        return cls()

    def transform(self, base: np.ndarray, active: np.ndarray | None) -> np.ndarray:
        base = np.asarray(base, dtype=float)
        if self.weight == 0.0 or active is None:
            return base
        zb = (base - self.base_mean) / self.base_sd
        za = (np.asarray(active, dtype=float) - self.active_mean) / self.active_sd
        return (zb + self.weight * za) * self.base_sd + self.base_mean

    @classmethod
    def fit(
        cls,
        base_oof: np.ndarray,
        active_oof: np.ndarray,
        Y: np.ndarray,
        weight_grid: tuple[float, ...],
        slope_grid: tuple[float, ...],
        min_gain: float,
    ) -> ActiveFusion:
        """Pick the weight with the best official score of the calibrated blend (out-of-fold)."""
        stats = {
            "base_mean": tuple(map(float, np.nanmean(base_oof, axis=0))),
            "base_sd": tuple(map(float, np.nanstd(base_oof, axis=0) + 1e-12)),
            "active_mean": tuple(map(float, np.nanmean(active_oof, axis=0))),
            "active_sd": tuple(map(float, np.nanstd(active_oof, axis=0) + 1e-12)),
        }
        totals: dict[float, float] = {}
        for w in sorted({0.0, *weight_grid}):
            fused = cls(w, **stats).transform(base_oof, active_oof)
            cal = CommonSlopeCalibrator.fit(fused, Y, slope_grid)
            totals[w] = score(Y, cal.transform(fused)).total
        best = max(totals, key=lambda w: (totals[w], -w))
        chosen = best if totals[best] >= totals[0.0] + min_gain else 0.0
        return cls(chosen, **stats)
