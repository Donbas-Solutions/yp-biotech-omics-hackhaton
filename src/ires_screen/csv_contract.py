"""Shared, standard-library-only parser for benchmark and submission files."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator
from pathlib import Path

from ires_screen.constants import SUBMISSION_COLS

INPUT_COLS = SUBMISSION_COLS[:2]


def read_rows(path: Path, *, reference: bool) -> Iterator[list[str]]:
    """Read keys literally (including leading zeroes and NA), checking every row."""
    delimiter = "\t" if reference and path.suffix.lower() in {".tsv", ".txt"} else ","
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        try:
            header = tuple(next(reader, ()))
            if header != SUBMISSION_COLS and not (reference and header == INPUT_COLS):
                expected = ",".join(SUBMISSION_COLS)
                if reference:
                    expected += " or " + ",".join(INPUT_COLS)
                raise ValueError(
                    f"{path}: missing required columns or bad order, expected {expected}"
                )
            for row in reader:
                location = f"{path}, line {reader.line_num}"
                if len(row) != len(header):
                    raise ValueError(f"{location}: expected {len(header)} fields, got {len(row)}")
                guid, sequence = row[:2]
                if not guid.strip() or not sequence.strip():
                    raise ValueError(f"{location}: empty guid or sequence")
                if guid != guid.strip() or sequence != sequence.strip():
                    raise ValueError(f"{location}: surrounding whitespace in guid or sequence")
                if guid in seen:
                    raise ValueError(f"{location}: duplicated guid")
                seen.add(guid)
                if not reference:
                    for index, field in enumerate(SUBMISSION_COLS[2:], start=2):
                        value = row[index]
                        try:
                            number = float(value)
                        except ValueError:
                            raise ValueError(f"{location}: expected a number in {field}") from None
                        if "_" in value or not math.isfinite(number) or number <= 0:
                            raise ValueError(f"{location}: {field} must be finite and positive")
                yield row
        except csv.Error as exc:
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    if not seen:
        raise ValueError(f"{path}: no records")
