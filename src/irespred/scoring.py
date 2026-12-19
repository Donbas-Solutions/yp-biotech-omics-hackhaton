"""Re-implementation of the organisers' scoring (scoring_leaflet.pdf).

``score`` works on log2 values. ``R_hi`` can be taken from the leaflet (benchmark value) or
recomputed on the evaluated split from the constant predictor kappa_c (``recompute_rhi=True``),
which is what we do inside cross-validation where the split differs from the benchmark.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .config import CELLS, KAPPA, PAIRS, R_HI, R_LO, WEIGHTS


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _spearman(a, b) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    r = spearmanr(a, b)[0]
    return 0.0 if np.isnan(r) else float(r)


def score(y_true: dict, y_pred: dict, recompute_rhi: bool = False, kappa: dict | None = None) -> dict:
    """Compute all blocks.

    y_true / y_pred: ``{cell: array of log2 values}``; NaN in y_true means "not measured"
    (such rows are ignored for that cell). Returns a flat dict with per-cell and total scores.
    """
    kappa = kappa or KAPPA
    out: dict = {}
    s1 = s2 = s3 = 0.0
    for c in CELLS:
        y, p = np.asarray(y_true[c], float), np.asarray(y_pred[c], float)
        m = ~np.isnan(y)
        y, p = y[m], p[m]
        act = y > 0
        pi = act.mean()
        if 0 < act.sum() < len(y):
            ap = average_precision_score(act, p)
            a1 = WEIGHTS["auprc"] * _clip01((ap - pi) / (1 - pi))
        else:
            ap, a1 = float("nan"), 0.0
        rho = _spearman(p[act], y[act]) if act.sum() > 2 else 0.0
        a2 = WEIGHTS["rank"] * _clip01(rho)
        if act.sum() > 0:
            rmse = float(np.sqrt(np.mean((p[act] - y[act]) ** 2)))
            r_hi = float(np.sqrt(np.mean((kappa[c] - y[act]) ** 2))) if recompute_rhi else R_HI[c]
            a3 = WEIGHTS["mag"] * _clip01((r_hi - rmse) / (r_hi - R_LO))
        else:
            rmse, r_hi, a3 = float("nan"), R_HI[c], 0.0
        out.update({f"auprc_{c}": ap, f"pi_{c}": pi, f"rho_{c}": rho, f"rmse_{c}": rmse,
                    f"rhi_{c}": r_hi, f"S1_{c}": a1, f"S2_{c}": a2, f"S3_{c}": a3})
        s1, s2, s3 = s1 + a1, s2 + a2, s3 + a3
    rd = []
    for c1, c2 in PAIRS:
        m = ~(np.isnan(y_true[c1]) | np.isnan(y_true[c2]))
        d_true = np.asarray(y_true[c1], float)[m] - np.asarray(y_true[c2], float)[m]
        d_pred = np.asarray(y_pred[c1], float)[m] - np.asarray(y_pred[c2], float)[m]
        r = _spearman(d_pred, d_true)
        out[f"rho_delta_{c1}_{c2}"] = r
        rd.append(r)
    s4 = WEIGHTS["delta"] * _clip01(float(np.mean(rd)))
    out.update({"S1": s1, "S2": s2, "S3": s3, "S4": s4, "total": s1 + s2 + s3 + s4})
    return out


def score_single(y_true, y_pred, cell: str, recompute_rhi: bool = False) -> dict:
    """Blocks 1-3 for one cell type (used by the single-cell-type specialist / bonus)."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    act = y > 0
    pi = act.mean()
    ap = average_precision_score(act, p)
    a1 = WEIGHTS["auprc"] * _clip01((ap - pi) / (1 - pi))
    rho = _spearman(p[act], y[act])
    rmse = float(np.sqrt(np.mean((p[act] - y[act]) ** 2)))
    r_hi = float(np.sqrt(np.mean((KAPPA[cell] - y[act]) ** 2))) if recompute_rhi else R_HI[cell]
    a3 = WEIGHTS["mag"] * _clip01((r_hi - rmse) / (r_hi - R_LO))
    return {"auprc": ap, "pi": pi, "rho": rho, "rmse": rmse, "S1": a1,
            "S2": WEIGHTS["rank"] * _clip01(rho), "S3": a3,
            "total": a1 + WEIGHTS["rank"] * _clip01(rho) + a3}


def training_kappa(df, cells=CELLS) -> dict:
    """Mean log2 activity of the training actives (recomputable from the training split)."""
    return {c: float(df.loc[df[f"log2_{c}"] > 0, f"log2_{c}"].mean()) for c in cells}
