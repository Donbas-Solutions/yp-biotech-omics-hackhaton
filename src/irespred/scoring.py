"""Scoring of the tree-head package: a thin adapter over the project's single scorer.

The leaflet formulas live in ``ires_screen.scoring``. This module only keeps the dictionary
interface used by the cross-validation helpers here, and the option to take ``R_hi`` from the
constant predictor on the evaluated split (``recompute_rhi=True``), which is what a cross-validation
needs because its split differs from the benchmark.
"""
from __future__ import annotations

import numpy as np

from ires_screen.scoring import score as _score

from .config import CELLS, KAPPA, PAIRS, R_HI


def _constant_rhi(y: np.ndarray, kappa: float, fallback: float) -> float:
    """Log2-RMSE of the constant predictor ``kappa`` on the actives of ``y``."""
    act = y[np.isfinite(y) & (y > 0)]
    return float(np.sqrt(np.mean((kappa - act) ** 2))) if act.size else fallback


def score(y_true: dict, y_pred: dict, recompute_rhi: bool = False, kappa: dict | None = None) -> dict:
    """All blocks as a flat dict. ``y_true`` / ``y_pred``: ``{cell: log2 array}``, NaN = not measured."""
    kappa = kappa or KAPPA
    Y = np.column_stack([np.asarray(y_true[c], dtype=float) for c in CELLS])
    P = np.column_stack([np.asarray(y_pred[c], dtype=float) for c in CELLS])
    r_hi = {
        c: _constant_rhi(Y[:, j], kappa[c], R_HI[c]) if recompute_rhi else R_HI[c]
        for j, c in enumerate(CELLS)
    }
    report = _score(Y, P, r_hi=r_hi)
    out: dict = {}
    for c in CELLS:
        s = report.cells[c]
        out.update(
            {
                f"auprc_{c}": s.auprc,
                f"pi_{c}": s.prevalence,
                f"rho_{c}": s.rho_active,
                f"rmse_{c}": s.rmse_active,
                f"rhi_{c}": r_hi[c],
                f"S1_{c}": s.s1,
                f"S2_{c}": s.s2,
                f"S3_{c}": s.s3,
            }
        )
    for (c1, c2), rho in zip(PAIRS, report.delta_rho, strict=True):
        out[f"rho_delta_{c1}_{c2}"] = rho
    out.update(
        {"S1": report.s1, "S2": report.s2, "S3": report.s3, "S4": report.s4, "total": report.total}
    )
    return out


def training_kappa(df, cells=CELLS) -> dict:
    """Mean log2 activity of the training actives (recomputable from the training split)."""
    return {c: float(df.loc[df[f"log2_{c}"] > 0, f"log2_{c}"].mean()) for c in cells}
