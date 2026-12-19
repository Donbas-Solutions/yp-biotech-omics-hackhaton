"""Spectrum-kernel ridge regression: the sequence-similarity (homology-style) expert."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import linalg

from ires_screen.features.kmers import kmer_index_matrix, l2_normalize_rows


class SpectrumKRR:
    """Kernel ridge regression with ``K(a, b) = cos(kmer_counts(a), kmer_counts(b)) ** power``.

    The elementwise power of a positive semi-definite kernel is positive semi-definite, so
    ``K + lam * I`` is always safely invertible. Outputs are fitted independently so that each can
    have its own missing rows (NaN), e.g. the 88 training rows without a hepatocyte measurement.
    """

    def __init__(self, k: int = 6, power: float = 3.0, lam: float = 0.3) -> None:
        self.k = k
        self.power = power
        self.lam = lam

    def _kernel(self, A, B) -> np.ndarray:
        return (A @ B.T).toarray().astype(np.float64) ** self.power

    def fit(self, seqs: Sequence[str], y: np.ndarray) -> SpectrumKRR:
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        self.X_ = l2_normalize_rows(kmer_index_matrix(seqs, self.k))
        K = self._kernel(self.X_, self.X_)
        self.rows_: list[np.ndarray] = []
        self.alpha_: list[np.ndarray] = []
        self.mean_: list[float] = []
        for j in range(y.shape[1]):
            rows = np.flatnonzero(np.isfinite(y[:, j]))
            mu = float(y[rows, j].mean())
            A = K[np.ix_(rows, rows)]
            A[np.diag_indices_from(A)] += self.lam
            self.rows_.append(rows)
            self.alpha_.append(linalg.solve(A, y[rows, j] - mu, assume_a="pos"))
            self.mean_.append(mu)
        return self

    def predict(self, seqs: Sequence[str]) -> np.ndarray:
        Xq = l2_normalize_rows(kmer_index_matrix(seqs, self.k))
        Kq = self._kernel(Xq, self.X_)
        out = np.empty((len(seqs), len(self.rows_)))
        for j, (rows, alpha, mu) in enumerate(
            zip(self.rows_, self.alpha_, self.mean_, strict=True)
        ):
            out[:, j] = Kq[:, rows] @ alpha + mu
        return out
