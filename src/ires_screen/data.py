"""Reading and validating the organizer files and writing the submission CSV."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ires_screen.constants import LOG2_CLIP, LOG2_COLS, REL_COLS, SUBMISSION_COLS
from ires_screen.csv_contract import INPUT_COLS, read_rows

TRAIN_REQUIRED: tuple[str, ...] = ("guid", "sequence", "cluster", *LOG2_COLS)


def normalize_sequence(seq: object) -> str:
    """Upper-case, strip whitespace, RNA -> DNA alphabet (the organizer files use T)."""
    return "".join(str(seq).split()).upper().replace("U", "T")


def _require(df: pd.DataFrame, columns: Sequence[str], where: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: missing required columns {missing}; found {list(df.columns)}")


def read_train(path: str | Path) -> pd.DataFrame:
    """Read the organizer-provided MPRA training table (TSV)."""
    raw = Path(path).read_bytes()
    df = pd.read_csv(BytesIO(raw), sep="\t")
    df.attrs["input_sha256"] = hashlib.sha256(raw).hexdigest()
    _require(df, TRAIN_REQUIRED, str(path))
    # Read identifiers literally without changing missing-value handling in measurement columns.
    df["guid"] = pd.read_csv(
        BytesIO(raw), sep="\t", usecols=["guid"], dtype=str, keep_default_na=False
    )["guid"]
    if df["sequence"].isna().any():
        raise ValueError(f"{path}: empty sequences found")
    df["sequence"] = df["sequence"].map(normalize_sequence)
    if (df["sequence"] == "").any():
        raise ValueError(f"{path}: empty sequences found")
    return df.reset_index(drop=True)


def read_input(path: str | Path) -> pd.DataFrame:
    """Read a submission-formatted CSV *without* predictions (``guid`` and ``sequence`` filled)."""
    rows = list(read_rows(Path(path), reference=True))
    columns = INPUT_COLS if len(rows[0]) == len(INPUT_COLS) else SUBMISSION_COLS
    return pd.DataFrame.from_records(rows, columns=columns)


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
    if df.empty or df["guid"].duplicated().any():
        raise ValueError("submission must contain records with unique guids")
    for key in INPUT_COLS:
        for value in df[key]:
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"invalid submission {key}")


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
    with TemporaryDirectory(dir=out.parent) as staging:
        temporary = Path(staging) / "submission.csv"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            df.to_csv(stream, index=False, float_format="%.8g")
        expected = df.loc[:, list(INPUT_COLS)].itertuples(index=False, name=None)
        for row, keys in zip(read_rows(temporary, reference=False), expected, strict=True):
            if tuple(row[:2]) != keys:
                raise ValueError("submission keys changed during export")
        temporary.replace(out)
    return out
