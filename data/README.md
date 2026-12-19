# Data

[Українська версія](README.uk.md)

Git tracks both README translations and `raw/.gitkeep` in this directory.
The organizers' data may not be redistributed without their permission, so we never commit it
(`.gitignore` and a pre-commit hook enforce this).

## Getting the data

```bash
make data            # clones https://github.com/YP-Biotech/KSEWinOmicsHackathon2026 into data/raw/
```

or point the code at an existing copy:

```bash
export IRES_TRAIN_PATH=/path/to/WinOmicsHack_YP_IRES_train.tsv
# or: ires-screen train --train /path/to/WinOmicsHack_YP_IRES_train.tsv
```

Resolution order for the training table: `--train` flag > `$IRES_TRAIN_PATH` > `data.train_path`
in the config (default `data/raw/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv`).

In PowerShell, set the path to an existing table for the current session.

```powershell
$env:IRES_TRAIN_PATH = "C:\path\to\WinOmicsHack_YP_IRES_train.tsv"
```

The [Warm-up audit](../warmup/README.md) reads the same table. Git ignores the full Warm-up dataset, source archives, benchmark and submission files.

## What the code expects

`WinOmicsHack_YP_IRES_train.tsv` (tab-separated), required columns:

| column | meaning |
|---|---|
| `guid`, `sequence` | identifier and sequence (DNA alphabet; `U` is converted to `T`) |
| `cluster` | identity cluster; used for grouped cross-validation (the benchmark split is by cluster) |
| `log2_mtubes`, `log2_tcell`, `log2_hepa` | measured log2 activity relative to the PV IRES (NaN = not measured) |
| `family` | optional; only used to balance CV folds and for the Picornaviridae-only report |

At inference only `guid` and `sequence` are used (the benchmark has no taxonomy or length columns).

## Extension datasets (not used by the model yet)

`Extension datasets/extension_rnaseq/` holds bulk RNA-seq from GEO series **GSE81965**
(myotubes), **GSE146023** (hepatocytes) and **GSE245739** (CD8+ T cells). Cite these series when
using them; see `docs/eda_findings.md` for the one place they inform our narrative (UNR/CSDE1 and
HNRNPA1 expression across the three cell types).
