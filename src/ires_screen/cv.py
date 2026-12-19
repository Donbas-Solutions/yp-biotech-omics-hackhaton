"""Cluster-grouped, activity-stratified cross-validation (mirrors how the benchmark was split)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

Fold = tuple[np.ndarray, np.ndarray]


def activity_pattern(Y: np.ndarray) -> np.ndarray:
    """Bit-mask of the cell types in which a sequence is active (log2 > 0; NaN counts as 0)."""
    Y = np.asarray(Y, dtype=float)
    return ((Y > 0) @ (2 ** np.arange(Y.shape[1]))).astype(int)


def stratification_labels(Y: np.ndarray, family: Sequence[str] | None = None) -> np.ndarray:
    """Labels used only to balance folds: activity pattern x (Picornaviridae or not)."""
    labels = activity_pattern(Y) * 2
    if family is not None:
        labels = labels + (np.asarray(family) == "Picornaviridae").astype(int)
    return labels


def make_folds(
    Y: np.ndarray,
    groups: Sequence[int],
    n_splits: int,
    seed: int,
    family: Sequence[str] | None = None,
    *,
    labels: Sequence[int] | None = None,
) -> list[Fold]:
    """Folds in which no identity cluster is split between train and test.

    ``labels`` replaces the default stratification (activity pattern x family) when a model
    balances its folds differently; the grouping and the splitter are the same.
    """
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"Need at least {n_splits} distinct clusters in this training partition")
    labels = stratification_labels(Y, family) if labels is None else np.asarray(labels)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # Rare activity patterns can have fewer members than n_splits; that is expected.
        warnings.simplefilter("ignore", UserWarning)
        return [
            (np.asarray(tr), np.asarray(te))
            for tr, te in splitter.split(np.zeros(len(labels)), labels, np.asarray(groups))
        ]
