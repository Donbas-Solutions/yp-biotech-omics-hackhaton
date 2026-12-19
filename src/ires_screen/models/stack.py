"""Two-level stacked regressor.

Level 1 (two experts, each produces three numbers = one per cell type):
  * ``SpectrumKRR``  - sequence similarity (k-mer spectrum kernel ridge regression);
  * ``PoolModel``    - expected assay-pool offsets from length / composition.
Level 2: one gradient-boosting regressor per cell type on [basic features, pool offsets, KRR].
Side head: a kernel model trained on true actives only (``ActiveHead``); the pipeline blends it
into the level-2 prediction with a small weight chosen out-of-fold (``ActiveFusion``).

Level-1 outputs used to *train* level 2 are out-of-fold (inner cluster-grouped CV), so the stacker
sees the same kind of noisy level-1 predictions it will get at inference time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ires_screen.config import Config
from ires_screen.cv import make_folds
from ires_screen.features.basic import basic_features
from ires_screen.features.kmers import kmer_frequencies
from ires_screen.features.motif import motif_features
from ires_screen.models.active import ActiveHead
from ires_screen.models.kernel import SpectrumKRR
from ires_screen.models.pools import PoolModel


def pool_features(seqs: Sequence[str], motif: bool = True) -> np.ndarray:
    """Features for the pool classifier.

    Basic descriptors + 1/2/3-mer frequencies (87 columns), plus the 63 sequence-element
    descriptors of ``features/motif.py`` when ``motif`` is set (150 columns).
    """
    blocks = [basic_features(seqs)] + [kmer_frequencies(seqs, k) for k in (1, 2, 3)]
    if motif:
        blocks.append(motif_features(seqs))
    return np.hstack(blocks)


class TwoLevelRegressor:
    def __init__(self, config: Config) -> None:
        self.config = config

    # -- level 1 ---------------------------------------------------------------------------
    def _fit_level1(self, seqs: list[str], X_pool: np.ndarray, Y: np.ndarray, groups: np.ndarray):
        cfg = self.config
        krr = SpectrumKRR(**asdict(cfg.kernel)).fit(seqs, Y)
        pool = PoolModel(cfg.pools, seed=cfg.seed).fit(seqs, X_pool, Y, groups)
        return krr, pool

    @staticmethod
    def _level1_predict(krr: SpectrumKRR, pool: PoolModel, seqs: list[str], X_pool: np.ndarray):
        return np.hstack([pool.expected_offsets(seqs, X_pool), krr.predict(seqs)])

    # -- public API ------------------------------------------------------------------------
    def fit(self, seqs: Sequence[str], Y: np.ndarray, groups: Sequence[int]) -> TwoLevelRegressor:
        cfg = self.config
        seqs = list(seqs)
        Y = np.asarray(Y, dtype=float)
        groups = np.asarray(groups)
        X_pool = pool_features(seqs, cfg.pools.use_motif)
        X_basic = basic_features(seqs)

        meta = np.zeros((len(seqs), 6))
        for tr, te in make_folds(Y, groups, cfg.cv.inner_splits, cfg.seed + 1):
            krr, pool = self._fit_level1([seqs[i] for i in tr], X_pool[tr], Y[tr], groups[tr])
            meta[te] = self._level1_predict(krr, pool, [seqs[i] for i in te], X_pool[te])

        self.krr_, self.pool_ = self._fit_level1(seqs, X_pool, Y, groups)

        X2 = np.hstack([X_basic, meta])
        s = cfg.stack
        self.level2_: list[HistGradientBoostingRegressor] = []
        for j in range(Y.shape[1]):
            rows = np.isfinite(Y[:, j])
            self.level2_.append(
                HistGradientBoostingRegressor(
                    max_iter=s.max_iter,
                    learning_rate=s.learning_rate,
                    max_leaf_nodes=s.max_leaf_nodes,
                    min_samples_leaf=s.min_samples_leaf,
                    l2_regularization=s.l2_regularization,
                    random_state=cfg.seed,
                ).fit(X2[rows], Y[rows, j])
            )
        self.active_ = ActiveHead(cfg.active).fit(seqs, Y) if cfg.active.enabled else None
        return self

    def predict_log2(self, seqs: Sequence[str]) -> np.ndarray:
        """Main prediction (log2), shape (n, 3)."""
        seqs = list(seqs)
        X_pool = pool_features(seqs, self.config.pools.use_motif)
        meta = self._level1_predict(self.krr_, self.pool_, seqs, X_pool)
        X2 = np.hstack([basic_features(seqs), meta])
        return np.column_stack([m.predict(X2) for m in self.level2_])

    def predict_heads(self, seqs: Sequence[str]) -> tuple[np.ndarray, np.ndarray | None]:
        """(main prediction, actives-only head or None when that head is disabled)."""
        seqs = list(seqs)
        active = None if self.active_ is None else self.active_.predict(seqs)
        return self.predict_log2(seqs), active
