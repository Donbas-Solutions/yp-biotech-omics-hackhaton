"""Sequence features of the LightGBM heads: k-mers, IRES motifs and windowed folding energy.

The block has 1440 columns in a fixed order:

``kmer``
    frequencies of all k-mers for k = 1 to 5, the length divided by 1000 and the GC fraction (1366)
``motif``
    AUG and Kozak context, pyrimidine tracts, ITAF-binding motifs and the composition of the 5'
    and 3' ends (63)
``winmfe``
    minimum free energy of 100 nt windows (step 50) and its z-score against composition shuffles
    (11)

Every value is computed from the sequence alone, so the same function serves training and
inference.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from ires_screen.trees.features import clean_seq

FEATURE_VERSION = "lgbm-v1"  # bump when a definition changes (invalidates the cache)

KMER_MAX = 5
WINDOW = 100
WINDOW_STEP = 50
SHUFFLES = 3


def _kmer_keys(k: int) -> list[str]:
    return ["".join(p) for p in itertools.product("ACGT", repeat=k)]


KMER_NAMES = [key for k in range(1, KMER_MAX + 1) for key in _kmer_keys(k)] + ["length", "gc"]


def kmer_features(seq: str) -> list[float]:
    n = len(seq)
    out: list[float] = []
    for k in range(1, KMER_MAX + 1):
        counts = Counter(seq[i : i + k] for i in range(n - k + 1))
        total = max(n - k + 1, 1)
        out += [counts.get(key, 0) / total for key in _kmer_keys(k)]
    out += [n / 1000, (seq.count("G") + seq.count("C")) / max(n, 1)]
    return out


def _longest_run(seq: str, chars: str) -> int:
    best = cur = 0
    for c in seq:
        if c in chars:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _count_overlapping(seq: str, pattern: str) -> int:
    return sum(1 for _ in re.finditer("(?=" + pattern + ")", seq))


_MOTIFS = [
    ("CCCAC", "CCCAC"),
    ("ITAF_PTB1", "TCTT"),
    ("ITAF_PTB2", "CTTTCT"),
    ("GNRA", "G[ACGT][AG]A"),
    ("miR122", "CACTCC"),
    ("CCC", "CCC"),
]


def motif_features(seq: str) -> dict[str, float]:
    n = len(seq)
    f: dict[str, float] = {}
    f["log_len"] = float(np.log(n))
    f["is_740_750"] = float(740 <= n <= 750)
    f["is_1000"] = float(n == 1000)
    aug = [m.start() for m in re.finditer("(?=ATG)", seq)]
    f["n_aug"] = len(aug)
    f["first_aug"] = (aug[0] if aug else n) / n
    f["last_aug"] = (aug[-1] if aug else n) / n
    f["last_aug_abs"] = aug[-1] if aug else n

    def kozak(p: int | None) -> tuple[float, float]:
        if p is None:
            return 0.0, 0.0
        purine = p >= 3 and seq[p - 3] in "AG"
        guanine = p + 3 < n and seq[p + 3] == "G"
        return float(purine), float(guanine)

    f["kozak_last_m3"], f["kozak_last_p4"] = kozak(aug[-1] if aug else None)
    f["kozak_first_m3"], f["kozak_first_p4"] = kozak(aug[0] if aug else None)
    f["run_y"] = _longest_run(seq, "CT")
    f["run_c"] = _longest_run(seq, "C")
    f["run_a"] = _longest_run(seq, "A")
    # the pyrimidine-richest 20 nt window and its distance to the nearest downstream AUG
    best, best_pos = -1, 0
    for i in range(0, max(n - 20, 0) + 1, 2):
        window = seq[i : i + 20]
        pyrimidines = window.count("C") + window.count("T")
        if pyrimidines > best:
            best, best_pos = pyrimidines, i
    downstream = [p - (best_pos + 20) for p in aug if p >= best_pos + 20]
    f["y20_max"] = best / 20
    f["y20_to_aug"] = min(downstream[0] if downstream else 300, 300)
    f["y20_pos"] = best_pos / n
    for name, pattern in _MOTIFS:
        f["n_" + name] = _count_overlapping(seq, pattern) / n * 1000
    for tag, part in (("h", seq[:100]), ("t", seq[-100:])):
        for k in (1, 2):
            counts = Counter(part[i : i + k] for i in range(len(part) - k + 1))
            total = max(len(part) - k + 1, 1)
            for key in _kmer_keys(k):
                f[f"{tag}_{key}"] = counts.get(key, 0) / total
    return f


MOTIF_NAMES = list(motif_features("ACGT" * 100))

WINDOW_NAMES = [
    "w_mfe_mean",
    "w_mfe_min",
    "w_mfe_max",
    "w_mfe_std",
    "w_z_mean",
    "w_z_min",
    "w_z_frac",
    "w_mfe_head",
    "w_z_head",
    "w_mfe_tail",
    "w_z_tail",
]

COLUMNS = KMER_NAMES + MOTIF_NAMES + WINDOW_NAMES


def sequence_seed(seq: str) -> int:
    """Seed of the composition shuffles: a function of the sequence, so inference repeats."""
    return zlib.crc32(seq.encode("ascii", "replace")) & 0x7FFFFFFF


def window_features(seq: str, seed: int | None = None) -> list[float]:
    """Windowed MFE statistics; ``seed`` defaults to a function of the sequence."""
    import RNA

    rng = random.Random(sequence_seed(seq) if seed is None else seed)
    mfes, zs = [], []
    for start in range(0, max(len(seq) - (WINDOW - 1), 1), WINDOW_STEP):
        window = seq[start : start + WINDOW]
        mfe = RNA.fold(window)[1] / len(window)
        shuffled = []
        for _ in range(SHUFFLES):
            letters = list(window)
            rng.shuffle(letters)
            shuffled.append(RNA.fold("".join(letters))[1] / len(window))
        mu, sd = float(np.mean(shuffled)), float(np.std(shuffled)) + 1e-3
        mfes.append(mfe)
        zs.append((mfe - mu) / sd)
    m, z = np.array(mfes), np.array(zs)
    return [
        m.mean(),
        m.min(),
        m.max(),
        m.std(),
        z.mean(),
        z.min(),
        (z < -2).mean(),
        m[0],
        z[0],
        m[-1],
        z[-1],
    ]


def _row(seq: str) -> list[float]:
    if not seq:
        return [0.0] * len(COLUMNS)
    return [*kmer_features(seq), *motif_features(seq).values(), *window_features(seq)]


def build(seqs, n_jobs: int = -1) -> np.ndarray:
    """Feature matrix (n, 1440), float32, for raw sequences in the given order."""
    cleaned = [clean_seq(s) for s in seqs]
    rows = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_row)(s) for s in cleaned)
    return np.asarray(rows, dtype=np.float32).reshape(len(cleaned), len(COLUMNS))


def cached(seqs, cache_dir: Path | None, n_jobs: int = -1) -> np.ndarray:
    """``build`` with an on-disk cache keyed by the sequence list (the folding is the slow part)."""
    if cache_dir is None:
        return build(seqs, n_jobs)
    cleaned = [clean_seq(s) for s in seqs]
    digest = hashlib.sha256(FEATURE_VERSION.encode())
    for s in cleaned:
        digest.update(s.encode())
        digest.update(b"|")
    path = Path(cache_dir) / f"lgbm_{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    block = build(cleaned, n_jobs)
    np.save(path, block)
    return block
