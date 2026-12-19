"""Loading the MPRA training table and the cached feature matrices."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import features


@dataclass
class FeatureSet:
    """All model inputs for an ordered list of sequences."""

    seqs: list[str]
    hand: pd.DataFrame
    kmer: dict[int, np.ndarray]
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.seqs)

    def take(self, idx) -> FeatureSet:
        idx = np.asarray(idx)
        return FeatureSet(
            [self.seqs[i] for i in idx],
            self.hand.iloc[idx].reset_index(drop=True),
            {k: v[idx] for k, v in self.kmer.items()},
            {k: v[idx] for k, v in self.extra.items()},
        )


def build_features(seqs, ks=(1, 2, 3, 4, 5, 6), n_jobs: int = -1) -> FeatureSet:
    seqs = [features.clean_seq(s) for s in seqs]
    return FeatureSet(
        seqs, features.hand_features(seqs, n_jobs=n_jobs), features.kmer_block(seqs, ks)
    )


def _digest(seqs) -> str:
    h = hashlib.sha256(features.FEATURE_VERSION.encode())
    for s in seqs:
        h.update(s.encode())
        h.update(b"|")
    return h.hexdigest()[:16]


def cached_features(seqs, cache_dir: Path, ks=(1, 2, 3, 4, 5, 6), n_jobs: int = -1) -> FeatureSet:
    """Feature set with an on-disk cache keyed by the sequence list (structure folding is slow)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    seqs = [features.clean_seq(s) for s in seqs]
    f = cache_dir / f"hand_{_digest(seqs)}.pkl"
    if f.exists():
        hand = pd.read_pickle(f)
    else:
        hand = features.hand_features(seqs, n_jobs=n_jobs)
        hand.to_pickle(f)
    return FeatureSet(seqs, hand, features.kmer_block(seqs, ks))
