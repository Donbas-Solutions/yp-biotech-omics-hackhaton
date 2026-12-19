"""Kernel expert for the activity *within* true actives (the blocks S2 and S3 measure)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ires_screen.config import ActiveHeadConfig
from ires_screen.models.kernel import SpectrumKRR


class ActiveHead:
    """One spectrum-kernel ridge model per cell type, fitted on rows with log2 activity > 0.

    Predictions are defined for every sequence (they extrapolate the active-only similarity
    structure), but only their ordering among actives is meant to be informative.
    """

    def __init__(self, cfg: ActiveHeadConfig) -> None:
        self.cfg = cfg

    def fit(self, seqs: Sequence[str], Y: np.ndarray) -> ActiveHead:
        Y = np.asarray(Y, dtype=float)
        cfg = self.cfg
        self.models_: list[SpectrumKRR | None] = []
        self.constants_: list[float] = []
        for j in range(Y.shape[1]):
            rows = np.flatnonzero(np.isfinite(Y[:, j]) & (Y[:, j] > 0))
            if rows.size < cfg.min_actives:
                self.models_.append(None)
                self.constants_.append(float(Y[rows, j].mean()) if rows.size else 0.0)
                continue
            model = SpectrumKRR(k=cfg.k, power=cfg.power, lam=cfg.lam)
            self.models_.append(model.fit([seqs[r] for r in rows], Y[rows, j]))
            self.constants_.append(float(Y[rows, j].mean()))
        return self

    def predict(self, seqs: Sequence[str]) -> np.ndarray:
        out = np.empty((len(seqs), len(self.models_)))
        for j, (model, const) in enumerate(zip(self.models_, self.constants_, strict=True)):
            out[:, j] = const if model is None else model.predict(seqs)[:, 0]
        return out
