"""Shared, standard-library-only parser for benchmark and submission files."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator
from pathlib import Path

from ires_screen.constants import SUBMISSION_COLS

INPUT_COLS = SUBMISSION_COLS[:2]


def _input_layout(first_line: str, preferred: str) -> tuple[str, int, int, int] | None:
    """(delimiter, guid index, sequence index, width) of a benchmark header, else None.

    The input is the organizers' file, so only the two columns the model needs are required: names
    are matched ignoring case and surrounding spaces, in any order and position, and the delimiter
    may be a comma, semicolon or tab. Other columns (empty prediction slots, notes) are ignored.
    """
    for delimiter in dict.fromkeys([preferred, ",", ";", "\t"]):
        try:
            header = next(csv.reader([first_line], delimiter=delimiter, strict=True), [])
        except csv.Error:
            continue
        names = [name.strip().lower() for name in header]
        if names.count("guid") == 1 and names.count("sequence") == 1:
            return delimiter, names.index("guid"), names.index("sequence"), len(header)
    return None


def read_rows(
    path: Path, *, reference: bool, columns: tuple[str, ...] = SUBMISSION_COLS
) -> Iterator[list[str]]:
    """Read keys literally (including leading zeroes and NA), checking every row.

    Outputs must match the submission header exactly. Inputs (``reference=True``) are read by
    column name and every row is yielded as ``[guid, sequence]``.
    """
    preferred = "\t" if reference and path.suffix.lower() in {".tsv", ".txt"} else ","
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            if reference:
                first = stream.readline()
                layout = _input_layout(first, preferred)
                if layout is None:
                    raise ValueError(
                        f"{path}: the header must contain the columns guid and sequence"
                    )
                delimiter, i_guid, i_seq, width = layout
                reader = csv.reader(stream, delimiter=delimiter, strict=True)
                offset = 1  # the header line was read before the csv reader started
            else:
                reader = csv.reader(stream, delimiter=",", strict=True)
                offset = 0
                header = tuple(next(reader, ()))
                if header != columns:
                    raise ValueError(
                        f"{path}: missing required columns or bad order, "
                        f"expected {','.join(columns)}"
                    )
                i_guid, i_seq, width = 0, 1, len(header)
            for row in reader:
                if reference and not row:
                    continue  # blank lines in the organizers' file are harmless
                location = f"{path}, line {reader.line_num + offset}"
                if len(row) != width:
                    raise ValueError(f"{location}: expected {width} fields, got {len(row)}")
                guid, sequence = row[i_guid], row[i_seq]
                if not guid.strip() or not sequence.strip():
                    raise ValueError(f"{location}: empty guid or sequence")
                if guid != guid.strip() or sequence != sequence.strip():
                    raise ValueError(f"{location}: surrounding whitespace in guid or sequence")
                if guid in seen:
                    raise ValueError(f"{location}: duplicated guid")
                seen.add(guid)
                if not reference:
                    for index, field in enumerate(columns[2:], start=2):
                        value = row[index]
                        try:
                            number = float(value)
                        except ValueError:
                            raise ValueError(f"{location}: expected a number in {field}") from None
                        if "_" in value or not math.isfinite(number) or number <= 0:
                            raise ValueError(f"{location}: {field} must be finite and positive")
                yield [guid, sequence] if reference else row
        except csv.Error as exc:
            raise ValueError(f"{path}, line {reader.line_num + offset}: {exc}") from exc
    if not seen:
        raise ValueError(f"{path}: no records")
