"""Sequence and RNA-structure features.

Feature groups (all computed from the RNA sequence only, so they apply to any metagenomic contig):

* ``comp``    - length, GC, nucleotide / dinucleotide summary statistics
* ``motif``   - IRES-relevant sequence elements (pyrimidine tracts, AUG context, GNRA loops, ...)
* ``struct``  - ViennaRNA MFE + partition-function features, base-pair-probability profile,
                helix / loop statistics parsed from the MFE structure
* k-mer spectra (``kmer_matrix``) - normalised k-mer frequencies, used by linear / kNN models
"""

from __future__ import annotations

import math
import re
import warnings
from functools import cache
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FEATURE_VERSION = "v2"  # bump when the feature definitions change (invalidates caches)
_VALID = set("ACGT")
_TRANS = str.maketrans({"U": "T", "u": "T"})
_COMPLEX_FOLD_LIMIT = 2200  # above this length the (slow) partition function is skipped


def clean_seq(seq: str) -> str:
    """Upper-case, U->T, strip whitespace; non-ACGT symbols become 'N'."""
    s = str(seq).strip().upper().translate(_TRANS)
    s = re.sub(r"\s+", "", s)
    return "".join(ch if ch in _VALID else "N" for ch in s)


# ----------------------------------------------------------------------------- k-mers
@cache
def kmer_names(k: int) -> tuple[str, ...]:
    return tuple("".join(p) for p in product("ACGT", repeat=k))


_ENC = np.full(256, -1, dtype=np.int64)
for _i, _ch in enumerate("ACGT"):
    _ENC[ord(_ch)] = _i


def encode(seq: str) -> np.ndarray:
    return _ENC[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def kmer_freq(seq: str, k: int) -> np.ndarray:
    """Normalised k-mer frequency vector (windows containing N are skipped)."""
    x = encode(seq)
    n = len(x) - k + 1
    out = np.zeros(4**k, dtype=np.float64)
    if n <= 0:
        return out
    idx = np.zeros(n, dtype=np.int64)
    ok = np.ones(n, dtype=bool)
    for j in range(k):
        xs = x[j : j + n]
        ok &= xs >= 0
        idx = idx * 4 + np.where(xs >= 0, xs, 0)
    idx = idx[ok]
    if len(idx):
        out = np.bincount(idx, minlength=4**k).astype(np.float64) / len(idx)
    return out


def kmer_matrix(seqs, k: int) -> np.ndarray:
    return np.vstack([kmer_freq(s, k) for s in seqs])


# ----------------------------------------------------------------------------- composition
def comp_features(seq: str) -> dict:
    n = max(len(seq), 1)
    c = {b: seq.count(b) / n for b in "ACGT"}
    f = {
        "length": float(len(seq)),
        "log_length": math.log(n),
        "gc": c["G"] + c["C"],
        "frac_A": c["A"],
        "frac_C": c["C"],
        "frac_G": c["G"],
        "frac_T": c["T"],
        "gc_skew": (c["G"] - c["C"]) / max(c["G"] + c["C"], 1e-9),
        "at_skew": (c["A"] - c["T"]) / max(c["A"] + c["T"], 1e-9),
        "frac_N": seq.count("N") / n,
        "cpg": seq.count("CG") / max(n - 1, 1),
        "upa": seq.count("TA") / max(n - 1, 1),
    }
    # Shannon entropy of 3-mers (low = repetitive / low-complexity)
    p = kmer_freq(seq, 3)
    p = p[p > 0]
    f["entropy_3mer"] = float(-(p * np.log2(p)).sum()) if len(p) else 0.0
    # GC in thirds (5'->3') - IRES often have GC-rich structured 5' domain
    for i in range(3):
        part = seq[i * n // 3 : (i + 1) * n // 3] or "A"
        f[f"gc_third{i + 1}"] = (part.count("G") + part.count("C")) / len(part)
    return f


# ----------------------------------------------------------------------------- motifs
_RE_YRUN = re.compile(r"[CT]{6,}")
_RE_GNRA = re.compile(r"G[ACGT][AG]A")
_RE_KOZAK = re.compile(r"[AG][ACGT]{2}ATGG")
_RE_POLYA = re.compile(r"A{8,}")
_RE_UUUCC = re.compile(r"TTT[CT]C")  # PTB/PCBP-type pyrimidine tract element
_RE_CCC = re.compile(r"C{3,}")  # poly(C) - PCBP2 (C-rich) binding
_RE_GGGG = re.compile(r"G{4,}")  # G-quadruplex-prone


def motif_features(seq: str) -> dict:
    n = max(len(seq), 1)
    yr = [m.group() for m in _RE_YRUN.finditer(seq)]
    atg = [m.start() for m in re.finditer("ATG", seq)]
    f = {
        "yrun_longest": float(max((len(r) for r in yr), default=0)),
        "yrun_count": float(len(yr)),
        "yrun_frac": sum(len(r) for r in yr) / n,
        "n_atg": float(len(atg)),
        "atg_per_kb": len(atg) / n * 1000,
        "atg_first_pos": (atg[0] / n) if atg else 1.0,
        "atg_last_pos": (atg[-1] / n) if atg else 0.0,
        "atg_in_kozak": float(len(_RE_KOZAK.findall(seq))),
        "gnra_per_kb": len(_RE_GNRA.findall(seq)) / n * 1000,
        "polya_count": float(len(_RE_POLYA.findall(seq))),
        "uuucc_per_kb": len(_RE_UUUCC.findall(seq)) / n * 1000,
        "polyc_per_kb": len(_RE_CCC.findall(seq)) / n * 1000,
        "polyg_per_kb": len(_RE_GGGG.findall(seq)) / n * 1000,
    }
    # longest open reading frame (ATG..stop) - IRES are followed by / contain coding sequence
    best = 0
    for st in atg:
        for j in range(st, len(seq) - 2, 3):
            if seq[j : j + 3] in ("TAA", "TAG", "TGA"):
                best = max(best, (j - st) // 3)
                break
        else:
            best = max(best, (len(seq) - st) // 3)
    f["longest_orf_codons"] = float(best)
    f["longest_orf_frac"] = best * 3 / n
    return f


# ----------------------------------------------------------------------------- structure
def _parse_structure(pt: list[int], n: int) -> dict:
    """Helix / loop statistics from a ViennaRNA pair table (1-based, pt[0]=n)."""
    pairs = [(i, pt[i]) for i in range(1, n + 1) if pt[i] > i]
    npairs = len(pairs)
    f = {"n_pairs_per_nt": npairs / n}
    if npairs == 0:
        f.update(
            {
                "n_helices": 0.0,
                "helix_len_mean": 0.0,
                "helix_len_max": 0.0,
                "n_hairpins": 0.0,
                "hairpin_loop_mean": 0.0,
                "n_multiloops": 0.0,
                "n_interior": 0.0,
                "span_max": 0.0,
                "span_mean": 0.0,
                "frac_long_range": 0.0,
                "ext_unpaired_frac": 1.0,
            }
        )
        return f
    # helices = maximal runs of stacked pairs
    pset = set(pairs)
    helix_lens, seen = [], set()
    for i, j in sorted(pairs):
        if (i, j) in seen:
            continue
        ln, a, b = 0, i, j
        while (a, b) in pset:
            seen.add((a, b))
            ln += 1
            a, b = a + 1, b - 1
        helix_lens.append(ln)
    # loop classification via child counting
    children = dict.fromkeys(pairs, 0)
    hp_sizes = []
    for i, j in pairs:
        # walk inside the pair, counting directly enclosed pairs
        k, cnt = i + 1, 0
        while k < j:
            if pt[k] > k:
                cnt += 1
                k = pt[k] + 1
            else:
                k += 1
        children[(i, j)] = cnt
        if cnt == 0:
            hp_sizes.append(j - i - 1)
    interior = sum(
        1 for (i, j), c in children.items() if c == 1 and pt[i + 1] != j - 1
    )  # exclude plain stacks
    multi = sum(1 for c in children.values() if c >= 2)
    spans = np.array([j - i for i, j in pairs], float)
    # exterior-loop unpaired fraction
    k, ext_unp = 1, 0
    while k <= n:
        if pt[k] > k:
            k = pt[k] + 1
        else:
            ext_unp += 1
            k += 1
    f.update(
        {
            "n_helices": len(helix_lens) / n * 100,
            "helix_len_mean": float(np.mean(helix_lens)),
            "helix_len_max": float(np.max(helix_lens)),
            "n_hairpins": len(hp_sizes) / n * 100,
            "hairpin_loop_mean": float(np.mean(hp_sizes)) if hp_sizes else 0.0,
            "n_multiloops": multi / n * 100,
            "n_interior": interior / n * 100,
            "span_max": float(spans.max() / n),
            "span_mean": float(spans.mean() / n),
            "frac_long_range": float((spans > 200).mean()),
            "ext_unpaired_frac": ext_unp / n,
        }
    )
    return f


def struct_features(seq: str, with_pf: bool = True) -> dict:
    """ViennaRNA features at 37 C. Falls back to zeros for degenerate input."""
    import RNA  # local import: keeps the module importable without ViennaRNA for tests

    names = _STRUCT_NAMES
    n = len(seq)
    if n < 8:
        return dict.fromkeys(names, 0.0)
    rna = seq.replace("T", "U").replace("N", "A")
    fc = RNA.fold_compound(rna)
    struct, mfe = fc.mfe()
    pt = list(RNA.ptable(struct))
    f = {"mfe": mfe, "mfe_per_nt": mfe / n, "paired_frac": 1 - struct.count(".") / n}
    f.update(_parse_structure(pt, n))
    if with_pf and n <= _COMPLEX_FOLD_LIMIT:
        fc.exp_params_rescale(mfe)
        _, g = fc.pf()
        kt = 0.61632  # kcal/mol at 37 C
        f["ens_energy_per_nt"] = g / n
        f["mfe_prob_log10"] = (g - mfe) / kt / math.log(10)  # log10 P(MFE structure)
        f["ens_diversity_per_nt"] = fc.mean_bp_distance() / n
        bpp = np.array(fc.bpp(), dtype=np.float64)[1:, 1:]
        bpp = bpp + bpp.T  # symmetric pair probability matrix
        pair_p = bpp.sum(axis=1).clip(0, 1)  # P(position i is paired)
        f["mean_pair_prob"] = float(pair_p.mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.concatenate([bpp, (1 - pair_p)[:, None]], axis=1).clip(1e-12, 1)
            ent = -(q * np.log(q)).sum(axis=1)
        f["pos_entropy_mean"] = float(ent.mean())
        seg = np.array_split(np.arange(n), 5)
        for i, ix in enumerate(seg):
            f[f"pair_prob_seg{i + 1}"] = float(pair_p[ix].mean())
            f[f"entropy_seg{i + 1}"] = float(ent[ix].mean())
        # fraction of high-confidence base pairs
        f["strong_pairs_per_nt"] = float((np.triu(bpp, 1) > 0.9).sum()) / n
    else:
        for k in names:
            f.setdefault(k, np.nan)
    return {k: float(f.get(k, np.nan)) for k in names}


_STRUCT_NAMES = (
    "mfe",
    "mfe_per_nt",
    "paired_frac",
    "n_pairs_per_nt",
    "n_helices",
    "helix_len_mean",
    "helix_len_max",
    "n_hairpins",
    "hairpin_loop_mean",
    "n_multiloops",
    "n_interior",
    "span_max",
    "span_mean",
    "frac_long_range",
    "ext_unpaired_frac",
    "ens_energy_per_nt",
    "mfe_prob_log10",
    "ens_diversity_per_nt",
    "mean_pair_prob",
    "pos_entropy_mean",
    *[f"pair_prob_seg{i}" for i in range(1, 6)],
    *[f"entropy_seg{i}" for i in range(1, 6)],
    "strong_pairs_per_nt",
)


# --------------------------------------------------------------------- positional / end-region
def region_features(seq: str) -> dict:
    """Composition of the 5'/3' ends and positional profiles.

    Many IRES end in a pyrimidine tract followed by a spacer and the start codon, and the 5' and 3'
    halves carry different structural domains, so *where* a feature sits matters, not only its
    count.
    """
    n = max(len(seq), 1)
    f = {}
    for tag, part in (
        ("5p100", seq[:100]),
        ("3p100", seq[-100:]),
        ("3p50", seq[-50:]),
        ("5p50", seq[:50]),
    ):
        m = max(len(part), 1)
        f[f"gc_{tag}"] = (part.count("G") + part.count("C")) / m
        f[f"y_{tag}"] = (part.count("C") + part.count("T")) / m
        f[f"a_{tag}"] = part.count("A") / m
    f["ends_atg"] = float(seq.endswith("ATG"))
    f["atg_in_last30"] = float("ATG" in seq[-30:])
    last_atg = seq.rfind("ATG")
    f["dist_last_atg"] = float(n - last_atg) if last_atg >= 0 else float(n)
    yr = list(_RE_YRUN.finditer(seq))
    f["dist_last_ytract_to_end"] = float(n - yr[-1].end()) if yr else float(n)
    f["ytract_pos_mean"] = (
        float(np.mean([(m.start() + m.end()) / 2 / n for m in yr])) if yr else 0.5
    )
    # profile in 5 equal segments (5'->3')
    for i in range(5):
        part = seq[i * n // 5 : (i + 1) * n // 5] or "A"
        f[f"pyr_seg{i + 1}"] = (part.count("C") + part.count("T")) / len(part)
        f[f"g_seg{i + 1}"] = part.count("G") / len(part)
    return f


# ----------------------------------------------------------------------------- orchestration
def _one(seq: str) -> dict:
    s = clean_seq(seq)
    f = comp_features(s)
    f.update(motif_features(s))
    f.update(region_features(s))
    f.update(struct_features(s))
    return f


def hand_features(seqs, n_jobs: int = -1) -> pd.DataFrame:
    """Composition + motif + structure features for a list of sequences (parallel)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_one)(s) for s in seqs)
    return pd.DataFrame(rows)


def kmer_block(seqs, ks=(1, 2, 3, 4, 5, 6)) -> dict[int, np.ndarray]:
    cleaned = [clean_seq(s) for s in seqs]
    return {k: kmer_matrix(cleaned, k) for k in ks}
