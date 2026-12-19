"""The tree-head model: IRES activity from composition, motif and ViennaRNA structure features.

Architecture (per cell type c in {mtubes, tcell, hepa}):

1. Features: composition + motif + positional + ViennaRNA structure descriptors (``features.py``).
2. Base heads (tree ensembles, several seeds each):
     * ``full``  - HistGradientBoosting and RandomForest regression of the complete log2 range
                   (keeps the sub-baseline structure that drives cell-type *discrimination*),
     * ``clip``  - the same regressors on log2 clipped at ``clip_low`` (spends capacity on the
                   region around/above the PV reference: better active-ranking and magnitude),
     * ``shared``- optional multi-task model over (sequence, cell type) rows; the cell type is
                   described by its ITAF expression profile from the RNA-seq extension dataset.
3. Blend: heads are z-scored with out-of-fold statistics and averaged with fixed weights.
4. Output calibration: ``log2 r_hat = kappa_c + beta * sd_c * (u_c - centre_c)``. S1/S2/S4 only
   depend on the ordering of ``r_hat`` (and a common scale for pairwise differences), so ``beta`` is
   free and is chosen to maximise the magnitude score (block 3). ``centre_c`` is the mean blended
   score of the training actives, so that predictions for actives are centred on the training-active
   mean ``kappa_c`` (the constant baseline of the leaflet) and then shrunk towards it.

All hyper-parameters live in ``ires_screen.config.TreesConfig``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from ires_screen.config import TreesConfig
from ires_screen.constants import CELL_TYPES, DEFAULT_SEED, LOG2_CLIP, R_LO
from ires_screen.cv import make_folds

from . import celltype, data

HEAD_GROUP = {
    "hgb_full": "full",
    "rf_full": "full",
    "hgb_clip": "clip",
    "rf_clip": "clip",
    "shared_clip": "clip",
}


def _hgb(cfg: TreesConfig, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        random_state=seed,
        max_iter=cfg.hgb_max_iter,
        learning_rate=cfg.hgb_learning_rate,
        max_depth=cfg.hgb_max_depth,
        min_samples_leaf=cfg.hgb_min_samples_leaf,
        l2_regularization=cfg.hgb_l2_regularization,
        max_features=cfg.hgb_max_features,
    )


def _rf(cfg: TreesConfig, seed: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        random_state=seed,
        n_estimators=cfg.rf_n_estimators,
        min_samples_leaf=cfg.rf_min_samples_leaf,
        max_features=cfg.rf_max_features,
        n_jobs=-1,
    )


def _desc_rows(X: np.ndarray, desc: np.ndarray, j: int) -> np.ndarray:
    return np.hstack([X, np.repeat(desc[j][None, :], len(X), axis=0)])


def strata(y: np.ndarray) -> np.ndarray:
    """Fold-balancing labels: joint activity pattern, "not measured" counted as its own class."""
    state = np.where(np.isnan(y), -1, (y > 0).astype(int))
    return pd.factorize(pd.MultiIndex.from_arrays(list(state.T)))[0]


# ----------------------------------------------------------------------------- base heads
@dataclass
class HeadSet:
    """Fitted base learners for one training set."""

    models: dict = field(default_factory=dict)  # (head, cell_idx) -> list of estimators
    shared: list = field(default_factory=list)  # multi-task estimators
    cells: tuple = CELL_TYPES


def fit_heads(
    X: np.ndarray,
    y: np.ndarray,
    desc: np.ndarray | None,
    cfg: TreesConfig,
    seed: int = DEFAULT_SEED,
    use_shared: bool = True,
    cells: tuple = CELL_TYPES,
) -> HeadSet:
    """Fit every head on (X, y). ``y`` is (n, n_cells) log2 with NaN = not measured."""
    hs = HeadSet(cells=cells)
    n_cells = y.shape[1]
    for j in range(n_cells):
        m = ~np.isnan(y[:, j])
        Xm, yy = X[m], y[m, j]
        yc = np.maximum(yy, cfg.clip_low)
        hs.models[("hgb_full", j)] = [_hgb(cfg, seed + s).fit(Xm, yy) for s in range(cfg.n_seeds)]
        hs.models[("hgb_clip", j)] = [_hgb(cfg, seed + s).fit(Xm, yc) for s in range(cfg.n_seeds)]
        hs.models[("rf_full", j)] = [_rf(cfg, seed).fit(Xm, yy)]
        hs.models[("rf_clip", j)] = [_rf(cfg, seed).fit(Xm, yc)]
    if use_shared and desc is not None and n_cells > 1:
        rows, ys = [], []
        for j in range(n_cells):
            m = ~np.isnan(y[:, j])
            rows.append(_desc_rows(X[m], desc, j))
            ys.append(np.maximum(y[m, j], cfg.clip_low))
        A, yy = np.vstack(rows), np.concatenate(ys)
        hs.shared = [_hgb(cfg, seed + s).fit(A, yy) for s in range(cfg.n_seeds)]
    return hs


def predict_heads(hs: HeadSet, X: np.ndarray, desc: np.ndarray | None) -> dict:
    """-> {head: (n, n_cells) raw predictions}."""
    out: dict = {}
    n_cells = len(hs.cells) if not hs.models else max(j for _, j in hs.models) + 1
    for (head, j), ests in hs.models.items():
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
    shrunken prediction must be centred on them (``mean(yhat | active) = kappa``), otherwise it is
    biased.
    """
    return np.array([np.nanmean(u_oof[y[:, j] > 0, j]) for j in range(y.shape[1])])


def to_log2(
    u: np.ndarray,
    kappa: np.ndarray,
    sd: np.ndarray,
    beta: float,
    centre: np.ndarray | float = 0.0,
) -> np.ndarray:
    """log2 ratio = kappa + beta * sd * (u - centre).

    Scores 1, 2 and 4 are invariant to this affine map when ``beta`` and ``centre`` shifts are
    common (ranks within a cell; Spearman of pairwise differences), so beta/centre only tune the
    magnitude.
    """
    return np.clip(kappa + beta * sd * (u - centre), *LOG2_CLIP)


def choose_beta(u_oof: np.ndarray, y: np.ndarray, kappa, sd, centre, grid=None) -> float:
    """Common shrinkage factor maximising the magnitude score (S3) on out-of-fold predictions."""
    grid = np.linspace(0.02, 0.5, 25) if grid is None else grid
    best, best_s = grid[0], -1.0
    for b in grid:
        yh = to_log2(u_oof, kappa, sd, b, centre)
        s3 = 0.0
        for j in range(y.shape[1]):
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

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        cells=CELL_TYPES,
        use_shared: bool = True,
        verbose: bool = False,
        config: TreesConfig | None = None,
    ) -> None:
        self.seed = seed
        self.config = config or TreesConfig()
        self.weights = {"full": self.config.weight_full, "clip": self.config.weight_clip}
        self.cells = tuple(cells)
        self.use_shared = use_shared and len(self.cells) > 1
        self.verbose = verbose

    # -- helpers
    def _log(self, *a):
        if self.verbose:
            print("[model]", *a, flush=True)

    def _X(self, fs: data.FeatureSet) -> np.ndarray:
        if getattr(self, "columns_", None) is None:
            self.columns_ = list(fs.hand.columns)
        return np.nan_to_num(fs.hand[self.columns_].to_numpy(float), nan=0.0)

    # -- training
    def fit(self, df: pd.DataFrame, fs: data.FeatureSet | None = None, cache_dir=None):
        t0 = time.time()
        cfg = self.config
        self.columns_ = None
        if fs is None:
            seqs = df["sequence"].tolist()
            fs = data.cached_features(seqs, cache_dir) if cache_dir else data.build_features(seqs)
        X = self._X(fs)
        y = df[[f"log2_{c}" for c in self.cells]].to_numpy(float)
        self.kappa_ = np.array(
            [np.nanmean(np.where(y[:, j] > 0, y[:, j], np.nan)) for j in range(len(self.cells))]
        )
        self.sd_ = np.nanstd(y, axis=0)
        self.desc_ = None
        if self.use_shared:
            d = celltype.descriptors()
            self.desc_ = d.loc[list(self.cells)].to_numpy(float)
            self.desc_genes_ = list(d.columns)

        # inner grouped OOF -> z-score statistics and shrinkage
        folds = make_folds(
            y, df["cluster"].to_numpy(), cfg.inner_folds, self.seed, labels=strata(y)
        )
        oof: dict = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k, (tr, te) in enumerate(folds):
                hs = fit_heads(
                    X[tr], y[tr], self.desc_, cfg, self.seed + k, self.use_shared, self.cells
                )
                for h, v in predict_heads(hs, X[te], self.desc_).items():
                    oof.setdefault(h, np.zeros((len(X), len(self.cells))))[te] = v
                self._log(f"inner fold {k + 1}/{len(folds)} done ({time.time() - t0:.0f}s)")
            self.stats_ = head_stats(oof)
            u_oof = blend(oof, self.stats_, self.weights)
            self.centre_ = active_centre(u_oof, y)
            self.beta_ = choose_beta(u_oof, y, self.kappa_, self.sd_, self.centre_)
            self.oof_u_ = u_oof  # kept for diagnostics / plots
            self.oof_log2_ = to_log2(u_oof, self.kappa_, self.sd_, self.beta_, self.centre_)
            self.heads_ = fit_heads(X, y, self.desc_, cfg, self.seed, self.use_shared, self.cells)
        self.n_train_ = len(df)
        self._log(f"fit done in {time.time() - t0:.0f}s, beta={self.beta_:.3f}")
        return self

    # -- inference
    def predict_u(self, fs: data.FeatureSet) -> np.ndarray:
        X = self._X(fs)
        return blend(predict_heads(self.heads_, X, self.desc_), self.stats_, self.weights)

    def predict_log2(self, fs: data.FeatureSet) -> np.ndarray:
        return to_log2(self.predict_u(fs), self.kappa_, self.sd_, self.beta_, self.centre_)

    def predict_sequences(self, seqs, n_jobs: int = -1) -> pd.DataFrame:
        """Raw sequences -> DataFrame of ratios (rel_<cell>) relative to the PV IRES."""
        fs = data.build_features(seqs, ks=(1,), n_jobs=n_jobs)
        return self.log2_to_frame(self.predict_log2(fs))

    def log2_to_frame(self, log2: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(2.0**log2, columns=[f"rel_{c}" for c in self.cells])

    # -- persistence
    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> IRESModel:
        return joblib.load(path)
