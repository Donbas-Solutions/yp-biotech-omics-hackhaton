"""The IRES activity model.

Architecture (per cell type c in {mtubes, tcell, hepa}):

1. Features: composition + motif + positional + ViennaRNA structure descriptors (``features.py``).
2. Base heads (tree ensembles, 3 seeds each):
     * ``full``  - HistGradientBoosting and RandomForest regression of the complete log2 range
                   (keeps the sub-baseline structure that drives cell-type *discrimination*),
     * ``clip``  - the same regressors on log2 clipped at ``CLIP_LOW`` (spends capacity on the
                   region around/above the PV reference: better active-ranking and magnitude),
     * ``shared``- one multi-task model over (sequence, cell type) rows; the cell type is described
                   by its ITAF expression profile from the RNA-seq extension dataset.
3. Blend: heads are z-scored with out-of-fold statistics and averaged with fixed weights.
4. Output calibration: ``log2 r_hat = kappa_c + beta * sd_c * (u_c - centre_c)``. S1/S2/S4 only depend
   on the ordering of ``r_hat`` (and a common scale for pairwise differences), so ``beta`` is free and
   is chosen to maximise the magnitude score (block 3). ``centre_c`` is the mean blended score of
   the training actives, so that predictions for actives are centred on the training-active mean
   ``kappa_c`` (the constant baseline of the leaflet) and then shrunk towards it.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)

from . import celltype, data
from .config import CELLS, LOG2_CLIP, R_LO, SEED
from .cv import make_splits
from .scoring import score, training_kappa

CLIP_LOW = -1.0
HGB_PARAMS = dict(max_iter=200, learning_rate=0.04, max_depth=6, min_samples_leaf=10,
                  l2_regularization=2.0, max_features=0.5)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=3, max_features=0.33, n_jobs=-1)
DEFAULT_WEIGHTS = {"full": 0.5, "clip": 0.5}
HEAD_GROUP = {"hgb_full": "full", "rf_full": "full", "hgb_clip": "clip", "rf_clip": "clip",
              "shared_clip": "clip", "hgb_clf": "clf", "rf_clf": "clf"}
# The 'clf' group (probability of log2 > 0) is implemented for the ablation study but gets weight 0:
# in grouped CV it did not improve any score block (see docs/RESULTS.md).
WITH_CLF = False


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- base heads
def _hgb_r(seed):
    return HistGradientBoostingRegressor(random_state=seed, **HGB_PARAMS)


def _hgb_c(seed):
    return HistGradientBoostingClassifier(random_state=seed, **HGB_PARAMS)


def _rf_r(seed):
    return RandomForestRegressor(random_state=seed, **RF_PARAMS)


def _rf_c(seed):
    return RandomForestClassifier(random_state=seed, **RF_PARAMS)


def _desc_rows(X, desc: np.ndarray, j: int):
    return np.hstack([X, np.repeat(desc[j][None, :], len(X), axis=0)])


@dataclass
class HeadSet:
    """Fitted base learners for one training set."""
    models: dict = field(default_factory=dict)       # (head, cell_idx) -> list of estimators
    shared: list = field(default_factory=list)       # multi-task estimators
    cells: tuple = CELLS


def fit_heads(X: np.ndarray, y: np.ndarray, desc: np.ndarray | None, seed: int = SEED,
              n_seeds: int = 3, use_shared: bool = True, with_clf: bool = WITH_CLF,
              cells: tuple = CELLS) -> HeadSet:
    """Fit every head on (X, y). ``y`` is (n, n_cells) log2 with NaN = not measured."""
    hs = HeadSet(cells=cells)
    n_cells = y.shape[1]
    for j in range(n_cells):
        m = ~np.isnan(y[:, j])
        Xm, yy = X[m], y[m, j]
        yc, ya = np.maximum(yy, CLIP_LOW), (yy > 0).astype(int)
        hs.models[("hgb_full", j)] = [_hgb_r(seed + s).fit(Xm, yy) for s in range(n_seeds)]
        hs.models[("hgb_clip", j)] = [_hgb_r(seed + s).fit(Xm, yc) for s in range(n_seeds)]
        hs.models[("rf_full", j)] = [_rf_r(seed).fit(Xm, yy)]
        hs.models[("rf_clip", j)] = [_rf_r(seed).fit(Xm, yc)]
        if with_clf:
            hs.models[("hgb_clf", j)] = [_hgb_c(seed + s).fit(Xm, ya) for s in range(n_seeds)]
            hs.models[("rf_clf", j)] = [_rf_c(seed).fit(Xm, ya)]
    if use_shared and desc is not None and n_cells > 1:
        rows, ys = [], []
        for j in range(n_cells):
            m = ~np.isnan(y[:, j])
            rows.append(_desc_rows(X[m], desc, j))
            ys.append(np.maximum(y[m, j], CLIP_LOW))
        A, yy = np.vstack(rows), np.concatenate(ys)
        hs.shared = [_hgb_r(seed + s).fit(A, yy) for s in range(n_seeds)]
    return hs


def predict_heads(hs: HeadSet, X: np.ndarray, desc: np.ndarray | None) -> dict:
    """-> {head: (n, n_cells) raw predictions}; classifiers are returned as logits."""
    out: dict = {}
    n_cells = len(hs.cells) if not hs.models else max(j for _, j in hs.models) + 1
    for (head, j), ests in hs.models.items():
        if head.endswith("clf"):
            p = np.mean([e.predict_proba(X)[:, 1] for e in ests], axis=0)
            v = _logit(p)
        else:
            v = np.mean([e.predict(X) for e in ests], axis=0)
        out.setdefault(head, np.zeros((len(X), n_cells)))[:, j] = v
    if hs.shared:
        sh = np.zeros((len(X), n_cells))
        for j in range(n_cells):
            sh[:, j] = np.mean([e.predict(_desc_rows(X, desc, j)) for e in hs.shared], axis=0)
        out["shared_clip"] = sh
    return out


# ----------------------------------------------------------------------------- blending
def blend(raw: dict, stats: dict, weights: dict, groups=HEAD_GROUP) -> np.ndarray:
    """z-score each head with OOF statistics, average inside a group, then across groups."""
    n = next(iter(raw.values())).shape[0]
    n_cells = next(iter(raw.values())).shape[1]
    num = np.zeros((n, n_cells))
    tot = 0.0
    for g, w in weights.items():
        heads = [h for h in raw if groups[h] == g]
        if not heads or w == 0:
            continue
        z = np.mean([(raw[h] - stats[h][0]) / stats[h][1] for h in heads], axis=0)
        num += w * z
        tot += w
    return num / max(tot, 1e-12)


def head_stats(oof_raw: dict) -> dict:
    return {h: (v.mean(axis=0), v.std(axis=0) + 1e-9) for h, v in oof_raw.items()}


def active_centre(u_oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean blended score of the *true actives* (out-of-fold): the pivot of the shrinkage.

    Block 3 is scored on true actives only, whose blended score is well above average, so the
    shrunken prediction must be centred on them (``mean(yhat | active) = kappa``) - otherwise it is biased.
    """
    return np.array([np.nanmean(u_oof[y[:, j] > 0, j]) for j in range(y.shape[1])])


def to_log2(u: np.ndarray, kappa: np.ndarray, sd: np.ndarray, beta: float,
            centre: np.ndarray | float = 0.0) -> np.ndarray:
    """log2 ratio = kappa + beta * sd * (u - centre).

    Scores 1, 2 and 4 are invariant to this affine map when ``beta`` and ``centre`` shifts are common
    (ranks within a cell; Spearman of pairwise differences), so beta/centre only tune the magnitude.
    """
    return np.clip(kappa + beta * sd * (u - centre), *LOG2_CLIP)


def choose_beta(u_oof: np.ndarray, y: np.ndarray, kappa, sd, centre, grid=None) -> float:
    """Common shrinkage factor maximising the magnitude score (S3) on out-of-fold predictions."""
    grid = np.linspace(0.02, 0.5, 25) if grid is None else grid
    best, best_s = grid[0], -1.0
    for b in grid:
        yh = to_log2(u_oof, kappa, sd, b, centre)
        s3 = 0.0
        for j, c in enumerate(CELLS[: y.shape[1]]):
            m = ~np.isnan(y[:, j]) & (y[:, j] > 0)
            if m.sum() < 5:
                continue
            rmse = np.sqrt(np.mean((yh[m, j] - y[m, j]) ** 2))
            r_hi = np.sqrt(np.mean((kappa[j] - y[m, j]) ** 2))
            s3 += np.clip((r_hi - rmse) / (r_hi - R_LO), 0, 1)
        if s3 > best_s:
            best, best_s = b, s3
    return float(best)


# ----------------------------------------------------------------------------- the model
class IRESModel:
    """Fit / predict wrapper. ``fit`` takes the MPRA training frame, ``predict`` raw sequences."""

    def __init__(self, seed: int = SEED, n_seeds: int = 3, weights: dict | None = None,
                 cells=CELLS, inner_folds: int = 4, use_shared: bool = True, verbose: bool = False):
        self.seed, self.n_seeds = seed, n_seeds
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.cells = tuple(cells)
        self.inner_folds = inner_folds
        self.use_shared = use_shared and len(self.cells) > 1
        self.verbose = verbose

    # -- helpers
    def _log(self, *a):
        if self.verbose:
            print("[model]", *a, flush=True)

    def _X(self, fs: "data.FeatureSet") -> np.ndarray:
        if getattr(self, "columns_", None) is None:
            self.columns_ = list(fs.hand.columns)
        return np.nan_to_num(fs.hand[self.columns_].to_numpy(float), nan=0.0)

    # -- training
    def fit(self, df: pd.DataFrame, fs: "data.FeatureSet | None" = None, cache_dir=None):
        t0 = time.time()
        warnings.filterwarnings("ignore")
        self.columns_ = None
        if fs is None:
            seqs = df["sequence"].tolist()
            fs = data.cached_features(seqs, cache_dir) if cache_dir else data.build_features(seqs)
        X = self._X(fs)
        cols = [f"log2_{c}" for c in self.cells]
        y = df[cols].to_numpy(float)
        self.kappa_ = np.array([np.nanmean(np.where(y[:, j] > 0, y[:, j], np.nan))
                                for j in range(len(self.cells))])
        self.sd_ = np.nanstd(y, axis=0)
        self.desc_ = None
        if self.use_shared:
            d = celltype.descriptors()
            self.desc_ = d.loc[list(self.cells)].to_numpy(float)
            self.desc_genes_ = list(d.columns)

        # inner grouped OOF -> z-score statistics and shrinkage
        splits = make_splits(df.reset_index(drop=True), self.inner_folds, 1, self.seed,
                             cells=self.cells)[0]
        oof: dict = {}
        for k, (tr, te) in enumerate(splits):
            hs = fit_heads(X[tr], y[tr], self.desc_, self.seed + k, self.n_seeds, self.use_shared,
                           cells=self.cells)
            for h, v in predict_heads(hs, X[te], self.desc_).items():
                oof.setdefault(h, np.zeros((len(X), len(self.cells))))[te] = v
            self._log(f"inner fold {k + 1}/{len(splits)} done ({time.time() - t0:.0f}s)")
        self.stats_ = head_stats(oof)
        u_oof = blend(oof, self.stats_, self.weights)
        self.centre_ = active_centre(u_oof, y)
        self.beta_ = choose_beta(u_oof, y, self.kappa_, self.sd_, self.centre_)
        self.oof_u_ = u_oof                       # kept for diagnostics / plots
        self.oof_log2_ = to_log2(u_oof, self.kappa_, self.sd_, self.beta_, self.centre_)

        self.heads_ = fit_heads(X, y, self.desc_, self.seed, self.n_seeds, self.use_shared,
                                cells=self.cells)
        self.n_train_ = len(df)
        self._log(f"fit done in {time.time() - t0:.0f}s, beta={self.beta_:.3f}")
        return self

    # -- inference
    def predict_u(self, fs: "data.FeatureSet") -> np.ndarray:
        X = self._X(fs)
        return blend(predict_heads(self.heads_, X, self.desc_), self.stats_, self.weights)

    def predict_log2(self, fs: "data.FeatureSet") -> np.ndarray:
        return to_log2(self.predict_u(fs), self.kappa_, self.sd_, self.beta_, self.centre_)

    def predict_sequences(self, seqs, n_jobs: int = -1) -> pd.DataFrame:
        """Raw sequences -> DataFrame of ratios (rel_<cell>) relative to the PV IRES."""
        fs = data.build_features(seqs, ks=(1,), n_jobs=n_jobs)
        return self.log2_to_frame(self.predict_log2(fs))

    def log2_to_frame(self, log2: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(2.0 ** log2, columns=[f"rel_{c}" for c in self.cells])

    # -- persistence
    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "IRESModel":
        return joblib.load(path)


# ----------------------------------------------------------------------------- evaluation
def cross_validate(df: pd.DataFrame, fs: "data.FeatureSet", splits, make_model, verbose=True) -> dict:
    """Honest nested CV: the whole model (incl. inner OOF stats and beta) is refit on each train fold."""
    n = len(df)
    pred = np.zeros((n, len(CELLS)))
    rows = []
    y_all = {c: df[f"log2_{c}"].to_numpy() for c in CELLS}
    for k, (tr, te) in enumerate(splits):
        m = make_model().fit(df.iloc[tr].reset_index(drop=True), fs.take(tr))
        pred[te] = m.predict_log2(fs.take(te))
        kap = training_kappa(df.iloc[tr])
        s = score({c: y_all[c][te] for c in CELLS}, {c: pred[te, j] for j, c in enumerate(CELLS)},
                  recompute_rhi=True, kappa=kap)
        s["fold"] = k
        rows.append(s)
        if verbose:
            print(f"  fold {k + 1}/{len(splits)} total={s['total']:.2f} "
                  f"(S1 {s['S1']:.2f} S2 {s['S2']:.2f} S3 {s['S3']:.2f} S4 {s['S4']:.2f})", flush=True)
    return {"pred": pred, "table": pd.DataFrame(rows)}
