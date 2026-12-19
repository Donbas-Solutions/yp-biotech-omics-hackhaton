from __future__ import annotations

import numpy as np
import pytest

from ires_screen.features import (
    basic_features,
    kmer_frequencies,
    kmer_index_matrix,
    l2_normalize_rows,
)


def test_kmer_counts_dinucleotides():
    X = kmer_index_matrix(["ACGT"], 2).toarray()[0]
    # AC=1, CG=6, GT=11 in base-4 index space (A0 C1 G2 T3)
    assert X.sum() == 3
    assert X[1] == X[6] == X[11] == 1


def test_windows_with_ambiguous_bases_are_skipped():
    X = kmer_index_matrix(["ACNGT"], 2).toarray()[0]
    assert X.sum() == 2  # AC and GT only; CN and NG are skipped


def test_index_space_is_fixed_and_frequencies_normalised():
    seqs = ["ACGTACGT", "TTTT", "AC"]
    X = kmer_index_matrix(seqs, 3)
    assert X.shape == (3, 64)
    F = kmer_frequencies(seqs, 3)
    assert F[0].sum() == pytest.approx(1.0)
    assert F[2].sum() == 0.0  # shorter than k: all-zero row, no NaN
    assert np.isfinite(F).all()


def test_invalid_k_rejected():
    with pytest.raises(ValueError):
        kmer_index_matrix(["ACGT"], 0)


def test_l2_normalisation_gives_unit_rows_and_keeps_zero_rows():
    X = l2_normalize_rows(kmer_index_matrix(["ACGTACGTAA", "AC"], 3))
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    assert norms[0] == pytest.approx(1.0)
    assert norms[1] == 0.0


def test_basic_features_values():
    out = basic_features(["GGCCATGATG"])
    assert out[0].tolist() == pytest.approx([0.01, 0.6, 0.2])  # 6 of 10 nt are G/C; 2 ATG
