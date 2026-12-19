# Дані

[English version](README.md)

У цій теці git відстежує лише цей файл, його англійську версію та `raw/.gitkeep`. Дані організаторів
не можна поширювати без їхнього дозволу, тому ми їх ніколи не комітимо (це забезпечують
`.gitignore` і pre-commit хук).

## Як отримати дані

```bash
make data            # клонує https://github.com/YP-Biotech/KSEWinOmicsHackathon2026 у data/raw/
```

або вкажіть коду шлях до наявної копії:

```bash
export IRES_TRAIN_PATH=/шлях/до/WinOmicsHack_YP_IRES_train.tsv
# або: ires-screen train --train /шлях/до/WinOmicsHack_YP_IRES_train.tsv
```

Порядок пошуку тренувальної таблиці: прапорець `--train` > `$IRES_TRAIN_PATH` > `data.train_path`
у конфігу (за замовчуванням `data/raw/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv`).

У PowerShell задайте шлях до наявної таблиці для поточного сеансу.

```powershell
$env:IRES_TRAIN_PATH = "C:\path\to\WinOmicsHack_YP_IRES_train.tsv"
```

[Аудит Warm-up](../warmup/README.uk.md) використовує ту саму таблицю. Повний набір Warm-up, архіви джерел, benchmark і готові файли здачі ігноруються Git.

## Що очікує код

`WinOmicsHack_YP_IRES_train.tsv` (розділювач табуляція), обов'язкові колонки:

| колонка | значення |
|---|---|
| `guid`, `sequence` | ідентифікатор і послідовність (алфавіт ДНК; `U` перетворюється на `T`) |
| `cluster` | кластер ідентичності; для крос-валідації по кластерах (спліт бенчмарку теж за кластерами) |
| `log2_mtubes`, `log2_tcell`, `log2_hepa` | виміряна log2-активність відносно PV IRES (NaN = не виміряно) |
| `family` | необов'язкова; використовується лише для балансування фолдів CV і звіту лише для Picornaviridae |

Під час інференсу використовуються тільки `guid` і `sequence` (у бенчмарку немає колонок таксономії
чи довжини).

## Датасети розширення (модель їх поки що не використовує)

`Extension datasets/extension_rnaseq/` містить bulk RNA-seq із серій GEO **GSE81965** (міотрубки),
**GSE146023** (гепатоцити) та **GSE245739** (CD8+ Т-клітини). Цитуйте ці серії, коли їх
використовуєте; єдине місце, де вони підтримують наш нарратив, описано в
`docs/eda_findings.uk.md` (експресія UNR/CSDE1 та HNRNPA1 у трьох типах клітин).
