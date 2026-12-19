"""Reading and validating the organizer files and writing the submission CSV."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ires_screen.constants import LOG2_CLIP, LOG2_COLS, REL_COLS, SUBMISSION_COLS

TRAIN_REQUIRED: tuple[str, ...] = ("guid", "sequence", "cluster", *LOG2_COLS)
INPUT_REQUIRED: tuple[str, ...] = ("guid", "sequence")


def normalize_sequence(seq: object) -> str:
    """Upper-case, strip whitespace, RNA -> DNA alphabet (the organizer files use T)."""
    return "".join(str(seq).split()).upper().replace("U", "T")


def _require(df: pd.DataFrame, columns: Sequence[str], where: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: missing required columns {missing}; found {list(df.columns)}")


def read_train(path: str | Path) -> pd.DataFrame:
    """Read the organizer-provided MPRA training table (TSV)."""
    df = pd.read_csv(path, sep="\t")
    _require(df, TRAIN_REQUIRED, str(path))
    df["sequence"] = df["sequence"].map(normalize_sequence)
    if (df["sequence"] == "").any():
        raise ValueError(f"{path}: empty sequences found")
    return df.reset_index(drop=True)


def read_input(path: str | Path) -> pd.DataFrame:
    """Read a submission-formatted CSV *without* predictions (``guid`` and ``sequence`` filled)."""
    p = Path(path)
    sep = "\t" if p.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(p, sep=sep, dtype={"guid": str, "sequence": str})
    _require(df, INPUT_REQUIRED, str(p))
    empty = (
        df["guid"].isna() | df["sequence"].isna() | (df["sequence"].astype(str).str.strip() == "")
    )
    if empty.any():
        raise ValueError(
            f"{p}: {int(empty.sum())} of {len(df)} rows have an empty guid or sequence. "
            "Is this the empty organizer template? Fill guid and sequence first."
        )
    if df["guid"].duplicated().any():
        raise ValueError(f"{p}: duplicated guid values")
    return df.reset_index(drop=True)


def log2_targets(df: pd.DataFrame) -> np.ndarray:
    """(n, 3) array of measured log2 activities (NaN where not measured)."""
    return df.loc[:, list(LOG2_COLS)].to_numpy(dtype=float)


def validate_submission(df: pd.DataFrame) -> None:
    """Raise when the table violates the submission contract (columns, finite, strictly > 0)."""
    if tuple(df.columns) != SUBMISSION_COLS:
        raise ValueError(f"submission columns must be {SUBMISSION_COLS}, got {tuple(df.columns)}")
    values = df.loc[:, list(REL_COLS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("submission contains NaN/inf predictions")
    if (values <= 0).any():
        raise ValueError("submission predictions must be strictly positive ratios")
    if df["guid"].isna().any() or df["guid"].duplicated().any():
        raise ValueError("submission guid must be unique and non-empty")


def make_submission(
    guid: Sequence[str], sequence: Sequence[str], log2_pred: np.ndarray
) -> pd.DataFrame:
    """Turn log2 predictions (n, 3) into the ratio table required by the organizers."""
    lo, hi = LOG2_CLIP
    ratios = np.exp2(np.clip(np.asarray(log2_pred, dtype=float), lo, hi))
    out = pd.DataFrame({"guid": list(guid), "sequence": list(sequence)})
    for j, col in enumerate(REL_COLS):
        out[col] = ratios[:, j]
    validate_submission(out)
    return out


def write_submission(df: pd.DataFrame, path: str | Path) -> Path:
    validate_submission(df)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.8g")
    return out
