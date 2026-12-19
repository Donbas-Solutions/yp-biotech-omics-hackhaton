"""Read-only CSV format check. Requires Python 3.9+."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ires_screen.csv_contract import read_rows


def check(path, reference=False):
    return {row[0]: row[1] for row in read_rows(path, reference=reference)}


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
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Формат CSV перевірено. Записів — {len(actual)}.")
    print("Склад звірено з вхідним CSV." if args.reference else "Склад записів не звірено.")


if __name__ == "__main__":
    main()
