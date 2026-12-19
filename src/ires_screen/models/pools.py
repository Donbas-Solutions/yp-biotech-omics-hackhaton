"""Assay-pool structure.

EDA finding (docs/eda_findings.md): sequences that are inactive in myotubes *and* T cells do not
scatter around a common floor. Their log2 activity sits on ~18 discrete levels (within-level SD
about 0.05-0.07 log2 for mtubes/tcell), shared by all three cell types. These levels are assay
batches ("pools"), not biology, but they carry most of the variance outside the Picornaviridae
actives, so we model them explicitly: discover pools from the background signature, classify
sequences into pools, and use the expected pool offsets as features.

Pool identity is not a pure function of length. Some pools are narrow length windows, others are
sub-libraries spread over all lengths. Besides length/composition the classifier therefore sees
*neighbour votes*: the pool labels of the most similar training sequences (6-mer cosine
similarity, sharpened by a power so close relatives dominate) and how similar the best neighbours
are. While training, the neighbours of a row exclude its own identity cluster, which mimics
inference on clusters the model has never seen.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier

from ires_screen.config import PoolConfig
from ires_screen.features.kmers import kmer_index_matrix, l2_normalize_rows

#: Number of most similar references summarised in the confidence feature.
TOP_NEIGHBOURS = 5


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


class NeighbourVotes:
    """Pool evidence from sequence neighbours (homology / common source).

    ``transform`` returns, per query, ``n_classes`` normalised votes followed by two confidence
    numbers: the similarity of the best neighbour and the mean of the top-5 similarities.
    """

    def __init__(self, k: int, power: float) -> None:
        self.k = k
        self.power = power

    def fit(
        self,
        seqs: Sequence[str],
        labels: np.ndarray,
        groups: np.ndarray,
        classes: np.ndarray,
    ) -> NeighbourVotes:
        self.ref_ = l2_normalize_rows(kmer_index_matrix(seqs, self.k))
        self.groups_ = np.asarray(groups)
        self.onehot_ = (np.asarray(labels)[:, None] == np.asarray(classes)[None, :]).astype(float)
        return self

    def transform(self, seqs: Sequence[str], groups: Sequence[int] | None = None) -> np.ndarray:
        """Votes for ``seqs``.

        ``groups`` are the identity clusters of the queries when they are themselves reference
        rows (training time): references from the same cluster are ignored, so a row never votes
        for itself or for its own isolates.
        """
        query = l2_normalize_rows(kmer_index_matrix(seqs, self.k))
        sim = (query @ self.ref_.T).toarray().astype(np.float64)
        if groups is not None:
            sim[np.asarray(groups)[:, None] == self.groups_[None, :]] = 0.0
        votes = (sim**self.power) @ self.onehot_
        total = votes.sum(axis=1, keepdims=True)
        total[total == 0.0] = 1.0
        top = -np.sort(-sim, axis=1)[:, :TOP_NEIGHBOURS]
        return np.hstack([votes / total, top[:, :1], top.mean(axis=1, keepdims=True)])


class PoolModel:
    """Predicts the expected (mtubes, tcell, hepa) background offsets of a sequence's pool."""

    def __init__(self, cfg: PoolConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed

    # -- features --------------------------------------------------------------------------
    def _features(
        self, seqs: Sequence[str], X: np.ndarray, groups: Sequence[int] | None = None
    ) -> np.ndarray:
        if self.votes_ is None:
            return X
        return np.hstack([X, self.votes_.transform(seqs, groups)])

    def _fit_classifier(self, F: np.ndarray, y: np.ndarray) -> HistGradientBoostingClassifier:
        """Fit with a guard against the rare collapse of multiclass boosting.

        A healthy fit reaches ~100 % training accuracy; a collapsed one predicts one class for
        everything (~20-25 %). In that case the fit is retried with 10x the L2 penalty and half
        the learning rate; a persistent failure is reported loudly instead of passing silently.
        """
        cfg = self.cfg
        l2, lr = cfg.l2_regularization, cfg.learning_rate
        for attempt in range(3):
            clf = HistGradientBoostingClassifier(
                max_iter=cfg.max_iter,
                learning_rate=lr,
                max_leaf_nodes=cfg.max_leaf_nodes,
                min_samples_leaf=cfg.min_samples_leaf,
                l2_regularization=l2,
                random_state=self.seed,
            ).fit(F, y)
            self.train_accuracy_ = float((clf.predict(F) == y).mean())
            if self.train_accuracy_ >= cfg.min_train_accuracy:
                return clf
            warnings.warn(
                f"pool classifier fit looks collapsed (train accuracy {self.train_accuracy_:.2f}, "
                f"attempt {attempt + 1}/3); "
                + ("retrying with stronger regularisation" if attempt < 2 else "keeping it"),
                stacklevel=3,
            )
            l2, lr = max(l2, 0.1) * 10.0, lr / 2.0
        return clf

    # -- API -------------------------------------------------------------------------------
    def fit(
        self, seqs: Sequence[str], X: np.ndarray, Y: np.ndarray, groups: Sequence[int]
    ) -> PoolModel:
        cfg = self.cfg
        Y = np.asarray(Y, dtype=float)
        groups = np.asarray(groups)
        labels = discover_pools(Y, cfg)
        ids, counts = np.unique(labels[labels >= 0], return_counts=True)
        keep = ids[counts >= cfg.min_pool_size]
        self.n_pools_ = int(keep.size)

        inactive = (Y[:, 0] < cfg.inactive_threshold) & (Y[:, 1] < cfg.inactive_threshold)
        base = Y[inactive] if inactive.any() else Y
        self.fallback_ = _nanmean_cols(base, _nanmean_cols(Y, 0.0))

        self.votes_: NeighbourVotes | None = None
        self.train_accuracy_ = float("nan")
        if keep.size < 2:  # nothing to classify; degrade gracefully to a constant offset
            self.clf_ = None
            self.means_ = None
            return self

        member = np.flatnonzero(np.isin(labels, keep))
        m_seqs = [seqs[i] for i in member]
        if cfg.use_neighbour_votes:
            self.votes_ = NeighbourVotes(cfg.vote_k, cfg.vote_power).fit(
                m_seqs, labels[member], groups[member], keep
            )
        F = self._features(m_seqs, np.asarray(X)[member], groups[member])
        self.clf_ = self._fit_classifier(F, labels[member])
        self.means_ = np.vstack(
            [_nanmean_cols(Y[labels == c], self.fallback_) for c in self.clf_.classes_]
        )
        return self

    def expected_offsets(self, seqs: Sequence[str], X: np.ndarray) -> np.ndarray:
        """(n, 3) probability-weighted pool means for unseen sequences."""
        if self.clf_ is None:
            return np.tile(self.fallback_, (len(X), 1))
        return self.clf_.predict_proba(self._features(seqs, np.asarray(X))) @ self.means_
