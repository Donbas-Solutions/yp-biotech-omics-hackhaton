"""Replica of the official scoring leaflet (blocks S1-S4). All arrays are in log2 space.

NaN in ``y_true`` (e.g. the 88 training rows without a hepatocyte measurement) is masked per cell
type for S1-S3 and per pair for S4, as the organizers' text says "pairs that are actually valid".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from ires_screen.constants import CELL_PAIRS, CELL_TYPES, R_HI, R_LO


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho; 0.0 for degenerate input (constant predictor, too few points)."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    rho = float(spearmanr(a, b).statistic)
    return 0.0 if np.isnan(rho) else rho


@dataclass(frozen=True)
class CellScore:
    prevalence: float
    auprc: float
    rho_active: float
    rmse_active: float
    n_active: int
    s1: float
    s2: float
    s3: float


@dataclass(frozen=True)
class ScoreReport:
    cells: dict[str, CellScore]
    delta_rho: tuple[float, float, float]

    @property
    def s1(self) -> float:
        return sum(c.s1 for c in self.cells.values())

    @property
    def s2(self) -> float:
        return sum(c.s2 for c in self.cells.values())

    @property
    def s3(self) -> float:
        return sum(c.s3 for c in self.cells.values())

    @property
    def s4(self) -> float:
        return 21.0 * _clip01(float(np.mean(self.delta_rho)))

    @property
    def total(self) -> float:
        return self.s1 + self.s2 + self.s3 + self.s4

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "S1": self.s1,
            "S2": self.s2,
            "S3": self.s3,
            "S4": self.s4,
            "cells": {k: asdict(v) for k, v in self.cells.items()},
            "delta_rho": {
                "mtubes-tcell": self.delta_rho[0],
                "mtubes-hepa": self.delta_rho[1],
                "tcell-hepa": self.delta_rho[2],
            },
        }

    def format(self) -> str:
        lines = [
            f"TOTAL {self.total:5.2f}/75 | S1 {self.s1:5.2f}/21  S2 {self.s2:5.2f}/18  "
            f"S3 {self.s3:5.2f}/15  S4 {self.s4:5.2f}/21"
        ]
        for name, c in self.cells.items():
            lines.append(
                f"  {name:7s} pi={c.prevalence:.2f} AUPRC={c.auprc:.3f} (S1 {c.s1:.2f}) | "
                f"rho_act={c.rho_active:+.3f} (S2 {c.s2:.2f}) | "
                f"RMSE_act={c.rmse_active:.3f} (S3 {c.s3:.2f}) | n_act={c.n_active}"
            )
        d = self.delta_rho
        lines.append(
            f"  delta rho  mtubes-tcell {d[0]:+.3f}  mtubes-hepa {d[1]:+.3f}  "
            f"tcell-hepa {d[2]:+.3f}"
        )
        return "\n".join(lines)


def constant_baseline_rmse(y_true: np.ndarray) -> dict[str, float]:
    """R_hi analogue computed from the data itself: log2-RMSE of the constant predictor on actives.

    The leaflet fixes R_hi on the (hidden) benchmark; when scoring cross-validated predictions on
    the *training* table, this is the matching reference (the constant predictor must score 0).
    """
    y_true = np.asarray(y_true, dtype=float)
    out: dict[str, float] = {}
    for j, cell in enumerate(CELL_TYPES):
        y = y_true[:, j]
        act = y[np.isfinite(y) & (y > 0)]
        out[cell] = float(np.sqrt(np.mean((act - act.mean()) ** 2))) if act.size else float("nan")
    return out


def bonus_score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Hepatocyte log2 metrics with three points per block and leaflet thresholds."""
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y.ndim != 1 or y.shape != pred.shape or not np.isfinite([y, pred]).all():
        raise ValueError("Expected aligned finite vectors for the bonus score")
    active = y > 0
    if not active.any() or active.all():
        raise ValueError("Both active and inactive records are needed for a bonus score")
    pi = float(active.mean())
    ap = float(average_precision_score(active, pred))
    rho = safe_spearman(pred[active], y[active])
    rmse = float(np.sqrt(np.mean((pred[active] - y[active]) ** 2)))
    hi = R_HI["hepa"]
    s1 = 3 * _clip01((ap - pi) / (1 - pi))
    s2 = 3 * _clip01(rho)
    s3 = 3 * _clip01((hi - rmse) / (hi - R_LO))
    return {
        "auprc": ap,
        "rho_active": rho,
        "rmse_active": rmse,
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "total": s1 + s2 + s3,
    }


def score(
    y_true: np.ndarray, y_pred: np.ndarray, r_hi: dict[str, float] | None = None
) -> ScoreReport:
    """Official score of ``y_pred`` against ``y_true`` (both log2); ``r_hi`` defaults to leaflet."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(CELL_TYPES):
        raise ValueError(f"expected two (n, 3) arrays, got {y_true.shape} and {y_pred.shape}")
    r_hi = R_HI if r_hi is None else r_hi

    cells: dict[str, CellScore] = {}
    for j, cell in enumerate(CELL_TYPES):
        m = np.isfinite(y_true[:, j])
        y, yh = y_true[m, j], y_pred[m, j]
        active = y > 0
        prevalence = float(active.mean())
        if 0 < active.sum() < len(active):
            auprc = float(average_precision_score(active.astype(int), yh))
        else:
            auprc = float("nan")
        s1 = 7 * _clip01((auprc - prevalence) / (1 - prevalence)) if np.isfinite(auprc) else 0.0
        rho = safe_spearman(yh[active], y[active])
        s2 = 6 * _clip01(rho)
        rmse = (
            float(np.sqrt(np.mean((yh[active] - y[active]) ** 2))) if active.any() else float("nan")
        )
        s3 = 5 * _clip01((r_hi[cell] - rmse) / (r_hi[cell] - R_LO)) if np.isfinite(rmse) else 0.0
        cells[cell] = CellScore(prevalence, auprc, rho, rmse, int(active.sum()), s1, s2, s3)

    deltas = []
    for i, j in CELL_PAIRS:
        m = np.isfinite(y_true[:, i]) & np.isfinite(y_true[:, j])
        d_true = y_true[m, i] - y_true[m, j]
        d_pred = y_pred[m, i] - y_pred[m, j]
        deltas.append(safe_spearman(d_pred, d_true))
    return ScoreReport(cells=cells, delta_rho=(deltas[0], deltas[1], deltas[2]))
