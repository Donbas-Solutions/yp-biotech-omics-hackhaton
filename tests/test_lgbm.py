"""Features and heads of the LightGBM ensemble member."""

import numpy as np
import pytest

pytest.importorskip("RNA")
pytest.importorskip("lightgbm")

from ires_screen.config import LgbmConfig
from ires_screen.lgbm import features
from ires_screen.lgbm.model import LgbmModel

SEQS = [
    "GGCTTTTAGCCCCCTTTCTTACGATGAAACCCGGGATGCCCAAA" * 8,
    "ACGTACGTTAGGCATCGATCGGATCGATTTACCGGATATATCGC" * 9,
    "cccaaauuugggccc" * 25,
]


def test_block_has_the_documented_columns():
    block = features.build(SEQS, n_jobs=1)
    assert block.shape == (3, 1440) == (3, len(features.COLUMNS))
    assert block.dtype == np.float32 and np.isfinite(block).all()
    assert len(features.KMER_NAMES) == 1366 and len(features.MOTIF_NAMES) == 63
    assert len(features.WINDOW_NAMES) == 11


def test_kmer_frequencies_sum_to_one_per_k():
    row = features.kmer_features(SEQS[0])
    start = 0
    for k in range(1, 6):
        assert sum(row[start : start + 4**k]) == pytest.approx(1.0)
        start += 4**k
    assert row[-2] == pytest.approx(len(SEQS[0]) / 1000)


def test_lowercase_and_uracil_give_the_same_features_as_clean_dna():
    rna, dna = (
        features.build([SEQS[2]], n_jobs=1),
        features.build([SEQS[2].upper().replace("U", "T")], n_jobs=1),
    )
    assert np.array_equal(rna, dna)


def test_features_depend_only_on_the_sequence():
    a, b = features.build(SEQS, n_jobs=1), features.build(SEQS[::-1], n_jobs=1)
    assert np.array_equal(a, b[::-1])


def test_window_seed_is_a_function_of_the_sequence():
    assert features.sequence_seed(SEQS[0]) == features.sequence_seed(SEQS[0])
    assert features.sequence_seed(SEQS[0]) != features.sequence_seed(SEQS[1])


def test_empty_sequence_gives_zeros():
    assert not features.build([""], n_jobs=1).any()


def test_cache_is_written_once_and_reused(tmp_path):
    first = features.cached(SEQS, tmp_path, n_jobs=1)
    files = list(tmp_path.glob("lgbm_*.npy"))
    assert len(files) == 1
    assert np.array_equal(first, features.cached(SEQS, tmp_path, n_jobs=1))
    assert np.array_equal(first, features.cached(SEQS, None, n_jobs=1))


def _table(n=120):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 12))
    Y = np.column_stack([X[:, 0] + 0.1 * rng.normal(size=n), X[:, 1], X[:, 2]])
    Y[::9, 2] = np.nan  # not measured
    return X, Y, np.repeat(np.arange(n // 2), 2)


def test_heads_learn_the_signal_and_report_out_of_fold_scores():
    X, Y, groups = _table()
    cfg = LgbmConfig(inner_folds=3, rounds=30, min_data_in_leaf=5, n_jobs=1)
    model = LgbmModel(cfg, seed=1).fit(X, Y, groups)
    assert model.oof_raw_.shape == Y.shape and np.isfinite(model.oof_raw_).all()
    assert np.corrcoef(model.oof_raw_[:, 0], Y[:, 0])[0, 1] > 0.5
    pred = model.predict_raw(X[:7])
    assert pred.shape == (7, 3) and np.isfinite(pred).all()


def test_heads_are_deterministic():
    X, Y, groups = _table()
    cfg = LgbmConfig(inner_folds=3, rounds=20, min_data_in_leaf=5, n_jobs=1)
    a = LgbmModel(cfg, seed=3).fit(X, Y, groups).predict_raw(X)
    b = LgbmModel(cfg, seed=3).fit(X, Y, groups).predict_raw(X)
    assert np.array_equal(a, b)
