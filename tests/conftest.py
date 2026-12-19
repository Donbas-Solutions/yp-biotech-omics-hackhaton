"""Shared fixtures: a small synthetic dataset with the same structure as the real one."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ires_screen.config import (
    CalibrationConfig,
    Config,
    CVConfig,
    KernelConfig,
    LgbmConfig,
    PoolConfig,
    StackConfig,
    TreesConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_TRAIN = REPO_ROOT / "data/raw/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv"

#: (length, log2 offsets for mtubes / tcell / hepa) of three assay "pools".
POOLS = [(300, (-2.8, -2.6, -0.1)), (420, (-3.2, -3.0, 0.2)), (560, (-2.4, -2.2, 0.0))]


def _synthetic(n: int = 240, seed: int = 0) -> pd.DataFrame:
    """Background set by length band (pool); 'active' rows are mutated copies of two ancestors.

    This mimics the real table: actives are homologous (Picornaviridae-like), everything else is
    unrelated sequence whose background level depends on the length band.
    """
    rng = np.random.default_rng(seed)
    acgt = list("ACGT")
    ancestors = ["".join(rng.choice(acgt, size=600)) for _ in range(2)]
    rows = []
    for i in range(n):
        length, offsets = POOLS[i % len(POOLS)]
        length += int(rng.integers(0, 10))
        active = rng.random() < 0.25
        if active:
            seq = list(ancestors[int(rng.integers(0, 2))][:length])
            for pos in rng.choice(length, size=int(0.08 * length), replace=False):
                seq[pos] = rng.choice(acgt)
            y = np.array([1.0, 1.2, 0.5]) + rng.normal(0, 0.25, 3)
        else:
            seq = list(rng.choice(acgt, size=length))
            y = np.array(offsets) + rng.normal(0, [0.03, 0.03, 0.2])
        rows.append(
            {
                "guid": f"g{i:04d}",
                "sequence": "".join(seq),
                "length": length,
                "cluster": i // 2,  # pairs of sequences share a cluster
                "family": "Picornaviridae" if active else "Other",
                "log2_mtubes": y[0],
                "log2_tcell": y[1],
                "log2_hepa": y[2],
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return _synthetic()


@pytest.fixture
def make_synthetic():
    return _synthetic


@pytest.fixture(scope="session")
def small_config() -> Config:
    """Tiny hyper-parameters so the full pipeline runs in a couple of seconds."""
    return Config(
        seed=7,
        cv=CVConfig(n_splits=3, inner_splits=3),
        kernel=KernelConfig(k=4, power=3.0, lam=0.3),
        pools=PoolConfig(max_iter=30, min_pool_size=5),
        stack=StackConfig(max_iter=40, learning_rate=0.1, min_samples_leaf=5),
        calibration=CalibrationConfig(enabled=True),
        trees=TreesConfig(n_seeds=1, inner_folds=3, hgb_max_iter=20, rf_n_estimators=20),
        lgbm=LgbmConfig(inner_folds=3, rounds=15, min_data_in_leaf=5, n_jobs=1),
    )


@pytest.fixture(scope="session")
def real_train_path() -> Path:
    if not REAL_TRAIN.exists():
        pytest.skip(f"organizer training table not available at {REAL_TRAIN}")
    return REAL_TRAIN
