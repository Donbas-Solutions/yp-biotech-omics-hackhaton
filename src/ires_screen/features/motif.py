"""Sequence-element descriptors: start codons, pyrimidine tracts, ITAF-type motifs, end composition.

The block has 63 columns: 23 scalars (length flags, AUG position and Kozak context, longest
pyrimidine / C / A runs, the best 20-nt pyrimidine window and its distance to the next AUG,
motif densities) followed by 1- and 2-mer composition of the first and last 100 nt (40 columns).
Length flags are included on purpose: assay pools are length windows (see docs/eda_findings.md).

Sequences are expected in the DNA alphabet (see ``ires_screen.data.normalize_sequence``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from itertools import product

import numpy as np

_AUG = re.compile(r"(?=ATG)")
#: (column name, regex) pairs for overlapping motif counts, reported per 1000 nt.
_MOTIFS: tuple[tuple[str, str], ...] = (
    ("n_CCCAC", "CCCAC"),
    ("n_ITAF_PTB1", "TCTT"),
    ("n_ITAF_PTB2", "CTTTCT"),
    ("n_GNRA", "G[ACGT][AG]A"),
    ("n_miR122", "CACTCC"),
    ("n_CCC", "CCC"),
)
_MOTIF_RES = tuple((name, re.compile(f"(?={pat})")) for name, pat in _MOTIFS)
_END = 100
_WINDOW = 20
_DISTANCE_CAP = 300

_SCALARS: tuple[str, ...] = (
    "log_len",
    "is_740_750",
    "is_1000",
    "n_aug",
    "first_aug",
    "last_aug",
    "last_aug_abs",
    "kozak_last_m3",
    "kozak_last_p4",
    "kozak_first_m3",
    "kozak_first_p4",
    "run_y",
    "run_c",
    "run_a",
    "y20_max",
    "y20_to_aug",
    "y20_pos",
    *(name for name, _ in _MOTIFS),
)


def _oligos(k: int) -> list[str]:
    return ["".join(p) for p in product("ACGT", repeat=k)]


MOTIF_FEATURE_NAMES: tuple[str, ...] = (
    *_SCALARS,
    *(f"{tag}_{o}" for tag in ("h", "t") for k in (1, 2) for o in _oligos(k)),
)


def _longest_run(seq: str, alphabet: str) -> int:
    best = 0
    for m in re.finditer(f"[{alphabet}]+", seq):
        best = max(best, m.end() - m.start())
    return best


def _kozak(seq: str, pos: int | None) -> tuple[float, float]:
    """(purine at -3, G at +4) around an AUG whose A sits at ``pos``."""
    if pos is None:
        return 0.0, 0.0
    purine = pos >= 3 and seq[pos - 3] in "AG"
    g_plus4 = pos + 3 < len(seq) and seq[pos + 3] == "G"
    return float(purine), float(g_plus4)


def _best_pyrimidine_window(seq: str) -> tuple[int, int]:
    """(pyrimidine count, start) of the richest 20-nt window, scanned in steps of 2 (first wins)."""
    pyr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    is_y = ((pyr == ord("C")) | (pyr == ord("T"))).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(is_y)])
    starts = np.arange(0, max(len(seq) - _WINDOW, 0) + 1, 2)
    counts = csum[np.minimum(starts + _WINDOW, len(seq))] - csum[starts]
    i = int(np.argmax(counts))
    return int(counts[i]), int(starts[i])


def _composition(segment: str, k: int) -> list[float]:
    total = max(len(segment) - k + 1, 1)
    counts: dict[str, int] = {}
    for i in range(len(segment) - k + 1):
        counts[segment[i : i + k]] = counts.get(segment[i : i + k], 0) + 1
    return [counts.get(o, 0) / total for o in _oligos(k)]


@cache
def _row(seq: str) -> tuple[float, ...]:
    n = len(seq)
    aug = [m.start() for m in _AUG.finditer(seq)]
    first, last = (aug[0], aug[-1]) if aug else (None, None)
    lm3, lp4 = _kozak(seq, last)
    fm3, fp4 = _kozak(seq, first)
    best, bpos = _best_pyrimidine_window(seq)
    downstream = [p - (bpos + _WINDOW) for p in aug if p >= bpos + _WINDOW]
    scalars = [
        float(np.log(n)),
        float(740 <= n <= 750),
        float(n == 1000),
        float(len(aug)),
        (first if aug else n) / n,
        (last if aug else n) / n,
        float(last if aug else n),
        lm3,
        lp4,
        fm3,
        fp4,
        float(_longest_run(seq, "CT")),
        float(_longest_run(seq, "C")),
        float(_longest_run(seq, "A")),
        best / _WINDOW,
        float(min(downstream[0] if downstream else _DISTANCE_CAP, _DISTANCE_CAP)),
        bpos / n,
        *(sum(1 for _ in rx.finditer(seq)) / n * 1000 for _, rx in _MOTIF_RES),
    ]
    ends = []
    for segment in (seq[:_END], seq[-_END:]):
        for k in (1, 2):
            ends.extend(_composition(segment, k))
    return tuple(scalars + ends)


def motif_features(seqs: Sequence[str]) -> np.ndarray:
    """(n, 63) descriptor matrix in the column order of ``MOTIF_FEATURE_NAMES``."""
    if any(len(s) == 0 for s in seqs):
        raise ValueError("motif features need non-empty sequences")
    return np.array([_row(s) for s in seqs], dtype=np.float64).reshape(len(seqs), -1)
