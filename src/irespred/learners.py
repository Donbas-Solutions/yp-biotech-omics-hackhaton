"""Base learners. Each maps (FeatureSet train, y_train, FeatureSet test) -> dict of predictions.

Output keys are ``"<learner>:reg_<cell>"`` (predicted log2 activity) and ``"<learner>:clf_<cell>"``
(probability that log2 > 0). Rows with unmeasured targets (NaN) are dropped per cell type.
Every learner is deterministic given ``seed``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .config import CELLS, SEED
from .data import FeatureSet

LEARNERS: dict[str, callable] = {}


def register(name):
    def deco(fn):
        LEARNERS[name] = fn
        return fn
    return deco


def _dense(fs: FeatureSet, ks, hand=True, hand_cols=None) -> np.ndarray:
    parts = [fs.kmer[k] for k in ks]
    if hand:
        h = fs.hand if hand_cols is None else fs.hand[hand_cols]
        parts.append(h.to_numpy(float))
    return np.hstack(parts)


def _prep(Xtr, Xte, kind="standard"):
    Xtr = np.nan_to_num(Xtr, nan=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0)
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    return np.clip(A, -8, 8), np.clip(B, -8, 8)


# ----------------------------------------------------------------------------- ridge / logistic
def _linear(prefix, ks, alpha_reg, C_clf):
    def fn(tr: FeatureSet, y: np.ndarray, te: FeatureSet, seed: int = SEED):
        A, B = _prep(_dense(tr, ks), _dense(te, ks))
        out = {}
        for j, c in enumerate(CELLS):
            m = ~np.isnan(y[:, j])
            yy = y[m, j]
            r = Ridge(alpha=alpha_reg).fit(A[m], yy)
            out[f"{prefix}:reg_{c}"] = r.predict(B)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LogisticRegression(C=C_clf, max_iter=400).fit(A[m], (yy > 0).astype(int))
            out[f"{prefix}:clf_{c}"] = clf.predict_proba(B)[:, 1]
        return out
    return fn


LEARNERS["ridge3"] = _linear("ridge3", (1, 2, 3), alpha_reg=300.0, C_clf=0.002)
LEARNERS["ridge4"] = _linear("ridge4", (1, 2, 3, 4), alpha_reg=800.0, C_clf=0.001)
LEARNERS["ridge5"] = _linear("ridge5", (1, 2, 3, 4, 5), alpha_reg=3000.0, C_clf=0.0003)


# ----------------------------------------------------------------------------- gradient boosting
def _hgb(prefix, ks, **kw):
    params = dict(max_iter=300, learning_rate=0.04, max_depth=4, min_samples_leaf=15,
                  l2_regularization=2.0, max_features=0.5)
    params.update(kw)

    def fn(tr, y, te, seed: int = SEED):
        A, B = _dense(tr, ks), _dense(te, ks)
        out = {}
        for j, c in enumerate(CELLS):
            m = ~np.isnan(y[:, j])
            yy = y[m, j]
            r = HistGradientBoostingRegressor(random_state=seed, **params).fit(A[m], yy)
            out[f"{prefix}:reg_{c}"] = r.predict(B)
            k = HistGradientBoostingClassifier(random_state=seed, **params).fit(A[m], (yy > 0).astype(int))
            out[f"{prefix}:clf_{c}"] = k.predict_proba(B)[:, 1]
        return out
    return fn


LEARNERS["hgb"] = _hgb("hgb", (1, 2, 3))


# ----------------------------------------------------------------------------- kNN on k-mer spectrum
def _l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-12)


def _knn(prefix, k_mer=5, n_nb=12, power=6.0):
    def fn(tr, y, te, seed: int = SEED):
        # centre the spectrum on the training mean so that cosine measures *specific* similarity
        A, B = tr.kmer[k_mer], te.kmer[k_mer]
        mu = A.mean(0, keepdims=True)
        A, B = _l2(A - mu), _l2(B - mu)
        S = B @ A.T
        order = np.argsort(-S, axis=1)[:, :n_nb]
        out = {}
        top = np.take_along_axis(S, order, 1)
        w = np.clip(top, 1e-6, None) ** power
        out[f"{prefix}:maxsim"] = top[:, 0]
        for j, c in enumerate(CELLS):
            yy = y[:, j]
            nb_y = yy[order]
            ok = ~np.isnan(nb_y)
            ww = w * ok
            val = np.where(ok, nb_y, 0.0)
            reg = (ww * val).sum(1) / np.maximum(ww.sum(1), 1e-12)
            act = (ww * np.where(ok, (nb_y > 0).astype(float), 0.0)).sum(1) / np.maximum(ww.sum(1), 1e-12)
            out[f"{prefix}:reg_{c}"] = reg
            out[f"{prefix}:clf_{c}"] = act
        return out
    return fn


LEARNERS["knn5"] = _knn("knn5", k_mer=5)
LEARNERS["knn4"] = _knn("knn4", k_mer=4, n_nb=20, power=4.0)


def run_learners(names, tr, y, te, seed: int = SEED) -> dict:
    out = {}
    for n in names:
        out.update(LEARNERS[n](tr, y, te, seed=seed))
    return out
