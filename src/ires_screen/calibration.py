"""Common-slope affine calibration of log2 predictions.

S1 (AUPRC), S2 (Spearman on actives) and S4 (Spearman of cell-type differences) are invariant to
a common positive rescaling ``y -> a_c + s * y`` with per-cell intercepts and one shared slope.
S3 (log2 RMSE on true actives) is not. A regressor trained on strongly bimodal data spreads its
predictions too widely, and shrinking them towards the mean of the actives with a shared slope can
change S3. The invariance holds within one fitted map, not across maps fitted on separate folds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ires_screen.constants import CELL_TYPES, R_HI, R_LO


@dataclass(frozen=True)
class CommonSlopeCalibrator:
    slope: float = 1.0
    intercepts: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def identity(cls) -> CommonSlopeCalibrator:
        return cls()

    @classmethod
    def fit(
        cls, pred_log2: np.ndarray, y_log2: np.ndarray, grid: tuple[float, ...]
    ) -> CommonSlopeCalibrator:
        """Pick the shared slope minimising the leaflet-weighted RMSE on true actives.

        For a given slope the MSE-optimal per-cell intercept matches the mean of the actives, so
        only the slope is searched. Weights are 1 / (R_hi - R_lo), as in the S3 formula.
        """
        pred = np.asarray(pred_log2, dtype=float)
        y = np.asarray(y_log2, dtype=float)
        weights = [1.0 / (R_HI[c] - R_LO) for c in CELL_TYPES]
        best: tuple[float, float, tuple[float, float, float]] | None = None
        for slope in grid:
            total = 0.0
            intercepts = []
            for j in range(len(CELL_TYPES)):
                m = np.isfinite(y[:, j]) & (y[:, j] > 0) & np.isfinite(pred[:, j])
                if not m.any():
                    intercepts.append(0.0)
                    continue
                u, t = pred[m, j], y[m, j]
                a = float(t.mean() - slope * u.mean())
                intercepts.append(a)
                total += weights[j] * float(np.sqrt(np.mean((a + slope * u - t) ** 2)))
            if best is None or total < best[0] - 1e-12:
                best = (total, float(slope), (intercepts[0], intercepts[1], intercepts[2]))
        assert best is not None, "empty slope grid"
        return cls(slope=best[1], intercepts=best[2])

    def transform(self, pred_log2: np.ndarray) -> np.ndarray:
        return np.asarray(pred_log2, dtype=float) * self.slope + np.asarray(self.intercepts)
