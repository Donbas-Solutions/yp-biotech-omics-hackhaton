"""Reading benchmark inputs and writing / validating submission files."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd

from .config import REL_COLS, SUBMISSION_COLS


def read_fasta(path) -> pd.DataFrame:
    recs, name, seq = [], None, []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(seq)))
            name, seq = line[1:].split()[0], []
        elif line.strip():
            seq.append(line.strip())
    if name is not None:
        recs.append((name, "".join(seq)))
    return pd.DataFrame(recs, columns=["guid", "sequence"])


def read_input(path) -> pd.DataFrame:
    """Benchmark file with at least ``guid`` and ``sequence`` (prediction columns are ignored).

    Accepts the organisers' CSV (5 columns, last three empty) or a FASTA file.
    """
    path = Path(path)
    if path.suffix.lower() in {".fa", ".fasta", ".fna"}:
        df = read_fasta(path)
    else:
        df = pd.read_csv(path, dtype={"guid": str, "sequence": str}, encoding="utf-8-sig",
                         keep_default_na=False)
    missing = {"guid", "sequence"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    df = df[["guid", "sequence"]].copy()
    df["guid"] = df["guid"].astype(str).str.strip()
    if df["guid"].duplicated().any():
        raise ValueError(f"{path}: duplicated guid values")
    if (df["guid"] == "").any():
        raise ValueError(f"{path}: empty guid")
    return df.reset_index(drop=True)


def write_submission(guid_seq: pd.DataFrame, preds: pd.DataFrame, path) -> pd.DataFrame:
    """Write ``guid,sequence,rel_mtubes,rel_tcell,rel_hepa`` (ratios, finite and > 0)."""
    out = guid_seq[["guid", "sequence"]].reset_index(drop=True).copy()
    for c in REL_COLS:
        out[c] = preds[c].to_numpy(float) if c in preds else float("nan")
    num = out[list(REL_COLS)]
    if not (num.notna().all().all() and (num > 0).all().all()):
        raise ValueError("predictions must be finite and strictly positive")
    out.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return out


def validate_submission(path, reference=None) -> int:
    """Format check equivalent to the organisers' checker. Returns the number of rows.

    Raises ValueError on the first problem. ``reference`` (optional) is the input CSV; the set of
    (guid, sequence) pairs must then match exactly.
    """
    seen: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh, strict=True)
        header = next(rd, None)
        if header != list(SUBMISSION_COLS):
            raise ValueError(f"header must be {','.join(SUBMISSION_COLS)}")
        for row in rd:
            where = f"{path}, line {rd.line_num}"
            if len(row) != len(SUBMISSION_COLS):
                raise ValueError(f"{where}: expected {len(SUBMISSION_COLS)} fields")
            guid, seq = row[:2]
            if not guid.strip() or not seq.strip():
                raise ValueError(f"{where}: empty guid/sequence")
            if guid in seen:
                raise ValueError(f"{where}: duplicated guid")
            seen[guid] = seq
            for name, v in zip(REL_COLS, row[2:]):
                try:
                    x = float(v)
                except ValueError:
                    raise ValueError(f"{where}: {name} is not a number") from None
                if not math.isfinite(x) or x <= 0:
                    raise ValueError(f"{where}: {name} must be finite and > 0")
    if not seen:
        raise ValueError("no records")
    if reference is not None:
        ref = read_input(reference)
        exp = dict(zip(ref["guid"], ref["sequence"]))
        if exp.keys() != seen.keys() or any(exp[k].strip() != seen[k].strip() for k in exp):
            raise ValueError("(guid, sequence) pairs differ from the reference input")
    return len(seen)
