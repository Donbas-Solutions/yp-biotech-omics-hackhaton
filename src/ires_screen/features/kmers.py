"""k-mer features in a fixed 4**k index space (so train and query sequences are comparable).

Windows containing anything other than A/C/G/T are skipped. Sequences are expected in the DNA
alphabet (see ``ires_screen.data.normalize_sequence``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

MAX_K = 12

_LUT = np.full(256, -1, dtype=np.int8)
for _i, _ch in enumerate(b"ACGT"):
    _LUT[_ch] = _i


def _kmer_codes(seq: str, k: int) -> np.ndarray:
    """Integer codes (base-4) of every valid k-mer window of ``seq``."""
    a = _LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]
    m = a.size - k + 1
    if m <= 0:
        return np.empty(0, dtype=np.int64)
    code = np.zeros(m, dtype=np.int64)
    valid = np.ones(m, dtype=bool)
    for j in range(k):
        w = a[j : j + m]
        valid &= w >= 0
        code = code * 4 + w
    return code[valid]


def kmer_index_matrix(seqs: Sequence[str], k: int) -> sparse.csr_matrix:
    """Sparse (n, 4**k) matrix of k-mer *counts*."""
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be in [1, {MAX_K}], got {k}")
    indptr = [0]
    indices: list[np.ndarray] = []
    data: list[np.ndarray] = []
    for s in seqs:
        codes = _kmer_codes(s, k)
        if codes.size:
            uniq, counts = np.unique(codes, return_counts=True)
            indices.append(uniq)
            data.append(counts.astype(np.float32))
            indptr.append(indptr[-1] + uniq.size)
        else:
            indptr.append(indptr[-1])
    idx = np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
    dat = np.concatenate(data) if data else np.empty(0, dtype=np.float32)
    return sparse.csr_matrix(
        (dat, idx, np.asarray(indptr, dtype=np.int64)), shape=(len(seqs), 4**k), dtype=np.float32
    )


def kmer_frequencies(seqs: Sequence[str], k: int) -> np.ndarray:
    """Dense (n, 4**k) k-mer frequencies; rows sum to 1 (all-zero rows stay zero)."""
    X = kmer_index_matrix(seqs, k).toarray()
    totals = X.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return X / totals


def l2_normalize_rows(X: sparse.csr_matrix) -> sparse.csr_matrix:
    """Scale rows to unit L2 norm (cosine geometry); zero rows are left unchanged."""
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sparse.diags(1.0 / norms) @ X).tocsr()
