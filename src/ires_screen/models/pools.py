"""Assay-pool structure.

EDA finding (docs/eda_findings.md): sequences that are inactive in myotubes *and* T cells do not
scatter around a common floor. Their log2 activity sits on ~18 discrete levels (within-level SD
about 0.05-0.07 log2 for mtubes/tcell), shared by all three cell types and determined mostly by
sequence length plus a sub-library effect. These levels are assay batches ("pools"), not biology,
but they carry most of the variance outside the Picornaviridae actives, so we model them
explicitly: discover pools from the background signature, classify sequences into pools, and use
the expected pool offsets as features.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier

from ires_screen.config import PoolConfig


def discover_pools(Y: np.ndarray, cfg: PoolConfig) -> np.ndarray:
    """Pool label per row (``-1`` = no pool), found among rows inactive in mtubes *and* tcell."""
    Y = np.asarray(Y, dtype=float)
    labels = np.full(len(Y), -1, dtype=int)
    inactive = (Y[:, 0] < cfg.inactive_threshold) & (Y[:, 1] < cfg.inactive_threshold)
    idx = np.flatnonzero(inactive)
    if idx.size >= cfg.min_samples:
        labels[idx] = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples).fit_predict(Y[idx, :2])
    return labels


def _nanmean_cols(A: np.ndarray, fallback: np.ndarray | float) -> np.ndarray:
    """Column means over finite entries; ``fallback`` where a column has no finite entry."""
    A = np.asarray(A, dtype=float)
    fb = np.broadcast_to(np.asarray(fallback, dtype=float), (A.shape[1],))
    out = np.empty(A.shape[1])
    for j in range(A.shape[1]):
        col = A[:, j][np.isfinite(A[:, j])]
        out[j] = col.mean() if col.size else fb[j]
    return out


class PoolModel:
    """Predicts the expected (mtubes, tcell, hepa) background offsets of a sequence's pool."""

    def __init__(self, cfg: PoolConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed

    def fit(self, X: np.ndarray, Y: np.ndarray) -> PoolModel:
        cfg = self.cfg
        Y = np.asarray(Y, dtype=float)
        labels = discover_pools(Y, cfg)
        ids, counts = np.unique(labels[labels >= 0], return_counts=True)
        keep = ids[counts >= cfg.min_pool_size]
        self.n_pools_ = int(keep.size)

        inactive = (Y[:, 0] < cfg.inactive_threshold) & (Y[:, 1] < cfg.inactive_threshold)
        base = Y[inactive] if inactive.any() else Y
        self.fallback_ = _nanmean_cols(base, _nanmean_cols(Y, 0.0))

        if keep.size < 2:  # nothing to classify; degrade gracefully to a constant offset
            self.clf_ = None
            self.means_ = None
            return self
        member = np.isin(labels, keep)
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=cfg.max_iter,
            learning_rate=cfg.learning_rate,
            max_leaf_nodes=cfg.max_leaf_nodes,
            min_samples_leaf=cfg.min_samples_leaf,
            random_state=self.seed,
        ).fit(X[member], labels[member])
        self.means_ = np.vstack(
            [_nanmean_cols(Y[labels == c], self.fallback_) for c in self.clf_.classes_]
        )
        return self

    def expected_offsets(self, X: np.ndarray) -> np.ndarray:
        """(n, 3) probability-weighted pool means."""
        if self.clf_ is None:
            return np.tile(self.fallback_, (len(X), 1))
        return self.clf_.predict_proba(X) @ self.means_
