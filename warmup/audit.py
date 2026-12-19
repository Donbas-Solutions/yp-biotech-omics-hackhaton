"""Audit the local TSV. Use --check to compare without writing."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ires_screen.paths import train_path

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="Compare with the saved audit.md")
parser.add_argument("--train", type=Path, help="Override IRES_TRAIN_PATH and the default TSV")
args = parser.parse_args()
source = train_path(args.train)
report = here / "audit.md"
if not source.is_file():
    parser.error(f"Missing input file: {source}. See data/README.md or supply --train.")
with source.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f, delimiter="\t", strict=True)
    header = next(reader, None)
    rows = list(reader)
if not header or not rows:
    parser.error("Expected a TSV header and at least one data row")
if len(set(header)) != len(header) or any(len(r) != len(header) for r in rows):
    raise ValueError("Duplicate headers or inconsistent row width")


def missing(value):
    return value.strip().lower() in {"", "na", "n/a", "nan", "null"}


def valid(key, value):
    try:
        if key.startswith(("rel_", "log2_")):
            return math.isfinite(float(value))
        if key.startswith("active_"):
            return float(value) in (0, 1)
        if key.startswith("n_celltypes_"):
            return int(value) in range(4)
        if key == "length":
            return int(value) > 0
        return True
    except ValueError:
        return False


n = len(rows)
digest = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
lines = [
    "# Перевірка файлу " + source.name,
    "",
    f"SHA-256 після заміни CRLF на LF `{digest}`",
    "",
    f"Рядків даних — {n}. Колонок — {len(header)}.",
    f"Повторних повністю однакових рядків — {n - len(set(map(tuple, rows)))}.",
    "",
    "| Поле | Заповнено | Пропущено | Частка пропусків | Помилки формату |",
    "|---|---:|---:|---:|---:|",
]
for key, col in zip(header, zip(*rows, strict=True), strict=True):
    values = [v.strip() for v in col if not missing(v)]
    count = len(values)
    errors = sum(not valid(key, v) for v in values)
    lines.append(f"| `{key}` | {count} | {n - count} | {(n - count) / n:.2%} | {errors} |")
    if key in ("guid", "sequence", "cluster"):
        lines.insert(5, f"Різних значень `{key}` — {len(set(values))}.")
partial = mismatch = length_mismatch = 0
lengths = []
gc_bins = Counter()
for row in rows:
    record = dict(zip(header, row, strict=True))
    sequence = record["sequence"].strip().upper()
    if sequence and set(sequence) <= {"A", "C", "G", "T"}:
        gc_bases = sequence.count("G") + sequence.count("C")
        gc_bins[min(19, 20 * gc_bases // len(sequence))] += 1
    if valid("length", record["length"]):
        length = int(record["length"])
        lengths.append(length)
        if not missing(record["sequence"]):
            length_mismatch += length != len(record["sequence"].strip())
    sizes = [
        sum(not missing(record[p + "_" + cell]) for p in ("rel", "log2", "active"))
        for cell in ("mtubes", "tcell", "hepa")
    ]
    partial += any(s in (1, 2) for s in sizes)
    mismatch += str(sizes.count(3)) != record["n_celltypes_measured"].strip()
lines += [
    "",
    f"Рядків із частково заповненою трійкою полів — {partial}.",
    f"Розбіжностей із лічильником вимірювань — {mismatch}.",
    "",
    "Порожні поля, NA, N/A, NaN і null вважаємо пропусками незалежно від регістру.",
    "Перевірено формат чисел, двійкових міток, лічильників і додатну цілу довжину. "
    "Для тексту перевірено лише заповненість.",
]
lines += [
    "",
    "## Розподіл довжини у вихідному файлі",
    "",
    f"Розбіжностей між указаною довжиною та кількістю символів — {length_mismatch}.",
    f"Рядків із пропущеною або некоректною довжиною — {n - len(lengths)}.",
]
if lengths:
    bin_width = 50
    bins = Counter((length - 1) // bin_width for length in lengths)
    peak = max(bins.values())
    lines += [
        f"Мінімум — {min(lengths)} нт, медіана — {median(lengths):g} нт, "
        f"максимум — {max(lengths)} нт.",
        "",
        "Кількість рядків за інтервалами довжини (нт).",
        "",
        "```text",
    ]
    for index in range(min(bins), max(bins) + 1):
        lower = index * bin_width + 1
        upper = (index + 1) * bin_width
        count = bins[index]
        bar = "█" * math.ceil(40 * count / peak)
        lines.append(f"{lower:>4}–{upper:<4}  {count:>5}  {bar}".rstrip())
    lines.append("```")
gc_count = sum(gc_bins.values())
lines += [
    "",
    "## Розподіл частки GC у вихідному файлі",
    "",
    f"Рядків у гістограмі — {gc_count}. Рядків із порожньою послідовністю "
    f"або символами поза алфавітом A, C, G, T — {n - gc_count}.",
]
if gc_count:
    peak = max(gc_bins.values())
    lines += [
        "",
        "Частка GC — відсоток символів G і C від довжини послідовності. "
        "Інтервали включають нижню межу. Останній інтервал включає 100 %.",
        "",
        "```text",
    ]
    for index in range(20):
        lower = index * 5
        upper = lower + 5
        count = gc_bins[index]
        bar = "█" * math.ceil(40 * count / peak)
        lines.append(f"{lower:>3}–{upper:<3} %  {count:>5}  {bar}".rstrip())
    lines.append("```")
lines += [
    "",
    "## Покриття даними про вторинну структуру",
    "",
    f"У вихідній таблиці MPRA немає полів із вимірюваннями або анотаціями вторинної структури. "
    f"Покриття такими даними — 0 із {n} рядків. "
    "Статистику вторинної структури за таблицею не наведено.",
]
text = "\n".join(lines) + "\n"
if args.check:
    if not report.is_file() or report.read_text(encoding="utf-8") != text:
        parser.exit(1, "audit.md is missing or differs from the computed report.\n")
    print("audit.md matches the input table.")
else:
    report.write_text(text, encoding="utf-8")
