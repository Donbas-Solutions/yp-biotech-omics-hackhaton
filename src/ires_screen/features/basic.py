"""Cheap global descriptors. Length matters a lot: it identifies the assay pool (see docs/)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BASIC_FEATURE_NAMES: tuple[str, ...] = ("length_kb", "gc_fraction", "n_atg_per10")


def basic_features(seqs: Sequence[str]) -> np.ndarray:
    """(n, 3): length in kb, GC fraction, number of ATG triplets / 10 (upstream-AUG burden)."""
    out = np.empty((len(seqs), len(BASIC_FEATURE_NAMES)), dtype=np.float64)
    for i, s in enumerate(seqs):
        out[i, 0] = len(s) / 1000.0
        out[i, 1] = (s.count("G") + s.count("C")) / max(len(s), 1)
        out[i, 2] = s.count("ATG") / 10.0
    return out
