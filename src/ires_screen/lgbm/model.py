"""LightGBM heads: one gradient-boosted regressor per cell type on the features of ``features.py``.

The heads are fitted on the measured rows of each cell type with the squared loss on the log2
ratio. ``fit`` also runs a grouped cross-validation on the training table, so that the ensemble
gets out-of-fold scores to standardise and calibrate the blend with.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed

from ires_screen.config import LgbmConfig
from ires_screen.constants import CELL_TYPES
from ires_screen.cv import make_folds
from ires_screen.trees.model import strata


def _params(cfg: LgbmConfig, seed: int) -> dict:
    return {
        "objective": "regression",
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": cfg.bagging_freq,
        "lambda_l2": cfg.lambda_l2,
        "seed": seed,
        "num_threads": 1,  # parallelism is over models, which also keeps every fit deterministic
        "verbose": -1,
    }


def _fit_one(X: np.ndarray, y: np.ndarray, cfg: LgbmConfig, seed: int):
    import lightgbm as lgb

    measured = ~np.isnan(y)
    return lgb.train(
        _params(cfg, seed), lgb.Dataset(X[measured], y[measured]), num_boost_round=cfg.rounds
    )


def _predict(boosters: list, X: np.ndarray) -> np.ndarray:
    return np.mean([b.predict(X) for b in boosters], axis=0)


class LgbmModel:
    """Fit on a table, predict raw log2 scores for feature rows."""

    def __init__(self, cfg: LgbmConfig | None = None, seed: int = 42) -> None:
        self.cfg = cfg or LgbmConfig()
        self.seed = seed

    def fit(self, X: np.ndarray, Y: np.ndarray, groups) -> LgbmModel:
        """``X`` (n, d) features, ``Y`` (n, 3) log2 with NaN for missing, ``groups`` cluster ids."""
        cfg, n_cells = self.cfg, Y.shape[1]
        folds = make_folds(Y, np.asarray(groups), cfg.inner_folds, self.seed, labels=strata(Y))
        jobs = [
            (k, j, s) for k in range(len(folds)) for j in range(n_cells) for s in range(cfg.n_seeds)
        ]
        jobs += [(None, j, s) for j in range(n_cells) for s in range(cfg.n_seeds)]

        def run(k, j, s):
            rows = folds[k][0] if k is not None else np.arange(len(X))
            return _fit_one(X[rows], Y[rows, j], cfg, self.seed + s)

        fitted = Parallel(n_jobs=cfg.n_jobs)(delayed(run)(*job) for job in jobs)
        oof = np.full(Y.shape, np.nan)
        final: dict[int, list] = {j: [] for j in range(n_cells)}
        inner: dict[tuple[int, int], list] = {}
        for (k, j, _), booster in zip(jobs, fitted, strict=True):
            if k is None:
                final[j].append(booster)
            else:
                inner.setdefault((k, j), []).append(booster)
        for (k, j), boosters in inner.items():
            held = folds[k][1]
            oof[held, j] = _predict(boosters, X[held])
        self.boosters_ = [final[j] for j in range(n_cells)]
        self.oof_raw_ = oof
        self.cells_ = CELL_TYPES[:n_cells]
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Raw log2 scores, uncalibrated, shape (n, n_cells)."""
        return np.column_stack([_predict(boosters, X) for boosters in self.boosters_])
