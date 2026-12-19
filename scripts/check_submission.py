"""Read-only CSV format check. Requires Python 3.9+."""

import argparse
import csv
import math
from pathlib import Path

HEADER = ["guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"]


def check(path, reference=False):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header != HEADER and not (reference and header == HEADER[:2]):
            raise ValueError(
                f"{path}: очікується заголовок {','.join(HEADER)}"
                + (" або guid,sequence" if reference else "")
            )
        for row in reader:
            location = f"{path}, рядок {reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: очікується {len(header)} полів")
            guid, sequence = row[:2]
            if not guid.strip() or not sequence.strip():
                raise ValueError(f"{location}: порожній guid або sequence")
            if guid != guid.strip() or sequence != sequence.strip():
                raise ValueError(f"{location}: зайві пробіли на краях guid або sequence")
            if guid in records:
                raise ValueError(f"{location}: повторний guid")
            records[guid] = sequence
            if reference:
                continue
            for index, field in enumerate(HEADER[2:], start=2):
                value = row[index]
                try:
                    number = float(value)
                except ValueError:
                    raise ValueError(f"{location}: {field} має містити число") from None
                if "_" in value or not math.isfinite(number) or number <= 0:
                    raise ValueError(f"{location}: {field} має бути скінченним числом > 0")
    if not records:
        raise ValueError(f"{path}: немає записів")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, metavar="CSV")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path, help="Заповнений вхідний CSV для звірки")
    mode.add_argument(
        "--input-only", action="store_true", help="Перевірити лише вхідний файл організаторів"
    )
    args = parser.parse_args()
    try:
        if args.input_only:
            records = check(args.submission, reference=True)
            print(f"Вхідний CSV перевірено. Записів — {len(records)}.")
            return
        actual = check(args.submission)
        if args.reference:
            expected = check(args.reference, reference=True)
            missing = len(expected.keys() - actual.keys())
            extra = len(actual.keys() - expected.keys())
            changed = sum(actual[key] != expected[key] for key in actual.keys() & expected.keys())
            if missing or extra or changed:
                raise ValueError(f"Пропущено {missing}, зайвих {extra}, змінено sequence {changed}")
    except (OSError, csv.Error, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Формат CSV перевірено. Записів — {len(actual)}.")
    print("Склад звірено з вхідним CSV." if args.reference else "Склад записів не звірено.")


if __name__ == "__main__":
    main()
