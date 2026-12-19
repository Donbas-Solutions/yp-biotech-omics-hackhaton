"""Cross-validation utilities: grouped splits that mimic the benchmark (N~430), OOF collection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CELLS, SEED
from .scoring import score, training_kappa


def make_splits(df: pd.DataFrame, n_splits: int = 4, repeats: int = 1, seed: int = SEED,
                groups: np.ndarray | None = None, cells=CELLS):
    """Grouped (no cluster leakage) + stratified (activity pattern) K-fold, repeated.

    4 folds of ~420 sequences match the size of the hidden benchmark (N = 430).
    ``groups`` defaults to the organisers' sequence-identity ``cluster`` column.
    """
    groups = df["cluster"].to_numpy() if groups is None else groups
    # Derive strata only from the targets available to this model.
    activity = df[[f"active_{c}" for c in cells]].fillna(-1).astype(int)
    strat = pd.factorize(pd.MultiIndex.from_frame(activity))[0]
    out = []
    for r in range(repeats):
        sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        out.append(list(sgk.split(np.zeros(len(df)), strat, groups)))
    return out


def eval_oof(df: pd.DataFrame, pred_log2: dict, splits, per_fold: bool = True) -> dict:
    """Score out-of-fold predictions fold by fold (kappa/R_hi recomputed on the training part)."""
    y = {c: df[f"log2_{c}"].to_numpy() for c in CELLS}
    rows = []
    for k, (tr, te) in enumerate(splits):
        kap = training_kappa(df.iloc[tr])
        s = score({c: y[c][te] for c in CELLS}, {c: pred_log2[c][te] for c in CELLS},
                  recompute_rhi=True, kappa=kap)
        s["fold"] = k
        rows.append(s)
    res = pd.DataFrame(rows)
    return {"mean": res.mean(numeric_only=True), "table": res}
