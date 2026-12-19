"""Aggregate QC report. Run with Python 3.10+ from any directory."""

import argparse
import csv
import sys
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ires_screen.paths import train_path

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--train", type=Path, help="Override IRES_TRAIN_PATH and the default TSV")
source = train_path(parser.parse_args().train)
if not source.is_file():
    parser.error(f"Missing input file: {source}. See data/README.md or supply --train.")
with source.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
n = len(rows)
seq = [r["sequence"].upper() for r in rows]
if not n or any(not s or set(s) - set("ACGT") for s in seq):
    raise ValueError("Expected non-empty DNA strings")
lines = [
    "# Описова статистика YP Biotech MPRA",
    "",
    "Усі записи мають однакову вагу. Графіки описують склад таблиці без поділу за активністю. "
    "Межі інтервалів зліва включено, справа виключено.",
    "",
]


def histogram(title, values, width):
    counts = Counter(int(v // width) for v in values)
    peak = max(counts.values())
    lines.extend(
        [
            "## " + title,
            "",
            f"Мінімум {min(values):.2f} · Медіана {median(values):.2f} · "
            f"Максимум {max(values):.2f}",
            "",
            "| Інтервал | Кількість | Частка | Гістограма |",
            "|---|---:|---:|:---|",
        ]
    )
    for i in range(min(counts), max(counts) + 1):
        k = counts[i]
        bar = "█" * ceil(24 * k / peak)
        lines.append(f"| [{i * width}, {(i + 1) * width}) | {k} | {100 * k / n:.1f}% | {bar} |")
    lines.append("")


histogram("Довжина, нуклеотиди", list(map(len, seq)), 100)
histogram("GC-вміст, %", [100 * (s.count("G") + s.count("C")) / len(s) for s in seq], 5)
length_mismatches = sum(len(s) != int(r["length"]) for r, s in zip(rows, seq, strict=True))
lines.extend(
    [
        "## Контроль цілісності",
        "",
        f"- Записів у таблиці — {n}.",
        f"- Повторів ідентифікаторів — {n - len({r['guid'] for r in rows})}.",
        f"- Повторів послідовностей — {n - len(set(seq))}.",
        f"- Розбіжностей із полем length — {length_mismatches}.",
        "",
        "## Заповненість полів",
        "",
        "| Поле | Порожніх | Заповнено |",
        "|---|---:|---:|",
    ]
)
for key in rows[0]:
    missing = sum(not r[key].strip() for r in rows)
    lines.append(f"| {key} | {missing} | {100 * (n - missing) / n:.1f}% |")
(base / "Warm-up-QC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
