<div align="center">

# ires-screen

**Predicts how strongly an RNA sequence works as an IRES in three human cell types.**

Entry of team Donbas Solutions in the *Finding New IRES Elements for Circular RNA* task of YP Biotech
(KSE Winter Omics Hackathon 2026).<br>
For a sequence of 300 to 1,000 nt, the model returns its activity relative to the poliovirus IRES
in myotubes, CD8+ T cells and hepatocytes.

**English** · [Українська](README.uk.md)

[![CI](https://github.com/Donbas-Solutions/yp-biotech-omics-hackhaton/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Donbas-Solutions/yp-biotech-omics-hackhaton/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-171717)](LICENSE)
![Python 3.13](https://img.shields.io/badge/Python-3.13-171717?logo=python&logoColor=white)
![scikit-learn 1.10](https://img.shields.io/badge/scikit--learn-1.10-171717?logo=scikitlearn&logoColor=white)
![ViennaRNA 2.8](https://img.shields.io/badge/ViennaRNA-2.8-171717)
![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-171717)
![Local CV 38.05 of 75](https://img.shields.io/badge/local_CV-38.05_%2F_75-171717)

[What it does](#what-it-does) · [Results](#results) · [How it works](#how-it-works) · [Data](#data) · [Project structure](#project-structure) · [Quick start](#quick-start) · [In depth](#in-depth) · [Documentation](#documentation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img src="docs/assets/results-light.svg" alt="Left: points per scoring block for the kernel/pool stack, the tree heads, the LightGBM heads and the ensemble, out of 21, 18, 15 and 21. Right: precision-recall curves of the ensemble for myotubes, T cells and hepatocytes." width="100%">
</picture>

</div>

## What it does

| Feature                        | What it does                                                                                                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Three outputs per sequence** | `rel_mtubes`, `rel_tcell` and `rel_hepa`: positive ratios to the PV IRES, where 1 means equal activity. The organizers score the log2 of these values.             |
| **Ensemble of three models**   | A kernel/pool stack, tree heads and LightGBM heads are blended 50/50 in two steps on z-scored out-of-fold scores, with a calibration after each step.             |
| **Assay background model**     | Inactive sequences sit on about 18 discrete activity levels that depend mostly on length. The kernel/pool stack predicts the level explicitly.                     |
| **RNA structure features**     | The tree heads use ViennaRNA minimum free energy, partition function, base-pair probabilities and helix and loop statistics next to composition and motif counts. |
| **Validation like the test**   | Nested cross-validation over identity clusters, the official formulas and thresholds, and a fixed split whose hash is stored in every report.                      |
| **Guarded submission**         | `scripts/check_submission.py` checks the CSV contract. A repository guard refuses organizer data and trained models in any commit, except the final ensemble.                               |
| **Hepatocyte bonus**           | The main model's `rel_hepa` column is the bonus submission. A separate specialist model was compared and scored lower.                                             |

## Results

Local estimate: nested cross-validation, five folds of whole clusters, seed 42, pooled held-out
predictions, official thresholds. Every outer training part refits all models and both calibrations.

| Model                    |     Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
| ------------------------ | --------: | ------: | ------: | ------: | ------: |
| Kernel/pool stack        |     36.37 |   13.85 |    6.59 |    0.00 |   15.93 |
| Tree heads               |     35.28 |   13.83 |    6.45 |    0.00 |   15.00 |
| LightGBM heads           |     35.90 |   13.61 |    6.23 |    0.00 |   16.05 |
| **Ensemble (submitted)** | **38.05** |   14.27 |    7.21 |    0.00 |   16.57 |

* The score on the hidden benchmark is unknown. The five fold totals are 38.9, 38.3, 39.2, 41.0 and 39.1
  (mean 39.28, SD 1.01), so a difference of one point between two models is within noise.
* The LightGBM heads add 0.50 points to the blend of the first two models (37.55), almost all in S4. The
  variant of their features was chosen after seeing results, so treat the gain as probable, not proven. See
  [ensemble](docs/ensemble.md#evidence).
* S3 is zero. The RMSE among actives is 0.673, 0.701 and 0.387 (myotubes, T cells, hepatocytes) and the
  official thresholds are 0.491, 0.698 and 0.386.
* Active myotube and T-cell sequences are almost all Picornaviridae. On Picornaviridae alone the ensemble
  scores 34.64.
* The numbers come from a Linux run. The same code on macOS moves a total by about 0.1.

Report: [reports/cv_ensemble.json](reports/cv_ensemble.json). Details: [validation](docs/validation.md).

## How it works

```mermaid
flowchart LR
    S[Sequence] --> A["Kernel/pool stack<br/>spectrum-kernel ridge, assay-pool model,<br/>boosting per cell type, actives-only head"]
    S --> V["ViennaRNA folding and<br/>89 composition, motif and<br/>positional features"]
    V --> T["Tree heads<br/>boosting and random forest,<br/>full-range and clipped"]
    S --> G["LightGBM heads<br/>1,440 k-mer, motif and<br/>windowed folding features"]
    A -->|z-score| B["Blend 50/50"]
    T -->|z-score| B
    B --> C["Calibration<br/>centre on actives, shrink"]
    C -->|"shift and scale"| D["Blend 50/50"]
    G -->|"shift and scale"| D
    D --> E["Calibration<br/>centre on actives, shrink"]
    E --> R["log2 to ratio<br/>2^x"]
```

1. The **kernel/pool stack** compares sequences by shared 6-mers, estimates which assay pool a sequence falls
   into from its length, composition and nearest neighbours, and feeds both into one gradient-boosting model per
   cell type. A kernel model trained on active sequences only is blended in with a small weight.
2. The **tree heads** fit gradient boosting (three seeds) and a random forest per cell type on 89 features.
   One group of heads sees the full log2 range, the other a range clipped at log2 = -1.
3. The **LightGBM heads** fit one gradient-boosting regressor per cell type on 1,440 features: k-mer
   frequencies, motif counts and windowed folding energies.
4. The **first blend** averages the z-scored out-of-fold scores of the stack and the tree heads with equal
   weights. A **calibration** centres it on the mean score of the training actives and shrinks it with one
   common factor chosen for S3.
5. The **second blend** averages that calibrated output with the LightGBM heads, each given one shift and
   one scale, and a second calibration follows. S1, S2 and S4 depend only on ranks and a common scale, so the
   calibrations cost nothing there.
6. The prediction is clipped to log2 in [-20, 10] and converted to a ratio with `2**x`.

### Stack

| Layer         | Choice                                                                                   |
| ------------- | ---------------------------------------------------------------------------------------- |
| Language      | Python 3.13                                                                              |
| Numerics      | NumPy, pandas, SciPy                                                                     |
| Models        | scikit-learn (gradient boosting, random forest, DBSCAN), LightGBM, kernel ridge in NumPy and SciPy |
| RNA folding   | ViennaRNA 2.8                                                                            |
| Configuration | YAML, mirrored by typed dataclasses                                                      |
| Persistence   | joblib                                                                                   |
| Quality       | pytest, ruff, pre-commit, GitHub Actions                                                 |

## Data

The organizer table has 1,686 sequences of 300 to 1,000 nt in 1,522 identity clusters. 88 rows have no
hepatocyte measurement. A sequence counts as active when its log2 ratio is above zero: 12.3 % of rows in
myotubes, 17.8 % in T cells and 56 % in hepatocytes. The 706 Picornaviridae sequences hold 98.6 % of the
active myotube rows and 99.0 % of the active T-cell rows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/data-dark.svg">
  <img src="docs/assets/data-light.svg" alt="Left: histograms of log2 activity in the three cell types. Right: log2 activity in T cells against myotubes, with Picornaviridae sequences marked." width="100%">
</picture>

Sequences that are inactive in myotubes and T cells do not scatter around one floor. They sit on 18 levels
that span about 4.4 log2 units in myotubes, more than the signal of the actives, and the level depends mostly
on length. The pattern looks like a property of the assay, so the model predicts it explicitly and the
documentation discloses it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pools-dark.svg">
  <img src="docs/assets/pools-light.svg" alt="Log2 activity against sequence length in myotubes and T cells. Inactive sequences form horizontal bands, one per background level." width="100%">
</picture>

The organizer data is not part of this repository. See the [data guide](data/README.md).

## Project structure

```text
.
├── src/ires_screen/        the package
│   ├── cli.py              train, predict and evaluate commands
│   ├── pipeline.py         kernel/pool stack: fit, predict, nested cross-validation
│   ├── ensemble.py         ensemble: fit, predict, nested cross-validation, calibration
│   ├── models/             kernel ridge, pool model, level-2 stack, actives-only head
│   ├── features/           basic, k-mer and sequence-element descriptors
│   ├── trees/              tree heads with ViennaRNA structure features
│   ├── lgbm/               LightGBM heads on k-mer, motif and windowed folding features
│   ├── scoring.py          the official S1 to S4 formulas
│   ├── evaluation.py       fixed outer split and pooled scoring
│   ├── calibration.py      common-slope calibration
│   ├── config.py           typed configuration, mirrors configs/default.yaml
│   └── bonus.py            hepatocyte specialist
├── configs/default.yaml    every hyper-parameter
├── scripts/                submission, split and repository checks; figures; bonus comparison
├── tests/                  168 tests on synthetic data, plus real-data checks when the table is present
├── reports/                cross-validation reports (cv_ensemble.json is the current one)
├── docs/                   documentation and figures; Ukrainian twins end in .uk.md
├── data/                   data guide; raw/ holds the organizer table and is git-ignored
├── models/                 the final trained ensemble (tracked) and the folding cache (git-ignored)
├── warmup/                 deliverables of the Warm-up stage
├── train.py, predict.py    entry points equal to `ires-screen train` and `ires-screen predict`
├── environment.yml         pinned environment
└── Makefile                shortcuts for the commands below
```

## Quick start

You need Conda (or micromamba) and the organizer training table. LightGBM also needs the OpenMP runtime of the
system: `brew install libomp` on macOS, `libgomp1` on Debian-based Linux.

```shell
conda env create -f environment.yml
conda activate ires-screen
python -m pytest
export IRES_TRAIN_PATH=/path/to/WinOmicsHack_YP_IRES_train.tsv
python train.py
python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv
python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv
```

| Command                          | Result                               | Time                                     |
| -------------------------------- | ------------------------------------ | ---------------------------------------- |
| `python -m pytest`               | 168 tests on synthetic data          | about 4 minutes                          |
| `python train.py`                | `models/ires_ensemble.joblib`, 36 MB | about 11 minutes on a laptop             |
| `python predict.py`              | submission CSV with positive ratios  | about 2 minutes for 430 sequences        |
| `python -m ires_screen evaluate` | `reports/local/cv_ensemble.json`     | about 23 minutes on 32 vCPUs             |

The final trained ensemble `models/ires_ensemble.joblib` is committed, so `predict.py` runs at once without training. It trains the model first only when the file is missing or `--retrain` is given. The file needs the pinned environment.

<details>
<summary><b>All commands</b></summary>

```shell
# command line
python -m ires_screen train    [--model-type ensemble|base] [--model PATH] [--train PATH] [--config PATH]
python -m ires_screen predict  --input CSV --output CSV [--model PATH] [--retrain]
python -m ires_screen evaluate [--report PATH] [--save-oof PATH]
python scripts/check_submission.py CSV [--reference INPUT_CSV | --input-only]
python scripts/check_cv.py [--export-folds PATH] [--oof PATH]
python scripts/check_repository.py [--history]

# hepatocyte bonus
python -m ires_screen.bonus train
python -m ires_screen.bonus predict --input CSV --output CSV

# shortcuts
make setup     # uv environment with development extras
make data      # clone the organizer repository into data/raw
make test      # pytest
make lint      # ruff check and format check
make cv        # nested cross-validation (MODEL=ensemble or MODEL=base)
make train     # fit and save the model
make predict INPUT=benchmark.csv
```

The full reference is in [docs/usage.md](docs/usage.md).

</details>

## In depth

<details>
<summary><b>Validation protocol</b></summary>

The outer split is `StratifiedGroupKFold` with five folds, seed 42, grouped by identity cluster and stratified
by activity pattern and Picornaviridae membership. The held-out sets contain 337, 337, 338, 337 and 337 rows.
The primary score pools all held-out predictions and applies the fixed thresholds of the organizers' leaflet.
Fold scores are diagnostics. `reports/cv_ensemble.json` stores the protocol name `nested_cluster_v2`, the
split hash and the thresholds, and `scripts/check_cv.py` verifies an external prediction table against them.
See [docs/validation.md](docs/validation.md).

</details>

<details>
<summary><b>Scoring</b></summary>

| Block | Points | Definition                                                                                          |
| ----- | -----: | --------------------------------------------------------------------------------------------------- |
| S1    |     21 | Average precision for detecting actives, 7 points per cell type, rescaled so the base rate scores 0 |
| S2    |     18 | Spearman correlation between predicted and measured activity among actives, 6 points per cell type  |
| S3    |     15 | RMSE of log2 among actives, 5 points per cell type, from the organizers' R_hi down to R_lo          |
| S4    |     21 | Spearman correlation of the pairwise log2 differences between cell types, averaged over three pairs |

R_lo is 0.1247. R_hi is 0.4911 for myotubes, 0.6976 for T cells and 0.3858 for hepatocytes. The scorer is
[`src/ires_screen/scoring.py`](src/ires_screen/scoring.py).

</details>

<details>
<summary><b>Model files and portability</b></summary>

A `.joblib` model is a pickle. It depends on the Python and library versions in `environment.yml` and on the
class paths `ires_screen.ensemble.EnsemblePipeline`, `ires_screen.trees.model.IRESModel` and
`ires_screen.lgbm.model.LgbmModel`. Train the model
in the environment that runs inference and load only models you trained yourself. A model trained on Linux
and loaded on macOS with the same pins predicted within 0.006 log2 of the native model. Models are derived from the organizer training table, so
the guard blocks every model except the final ensemble.

</details>

<details>
<summary><b>Limitations</b></summary>

* The assay background varies with length and pool. A benchmark with a different mix of lengths or pools
  could score lower.
* Ranking within the actives is weak: Spearman 0.24 in myotubes, 0.44 in T cells and 0.52 in hepatocytes.
* The model has seen almost no active sequences outside Picornaviridae in myotubes and T cells.
* Calibration narrows the predictions, so the magnitude of an individual ratio is not reliable.
* Design choices were made on the same 1,686 rows that produce the estimate.

The complete list is in [docs/validation.md](docs/validation.md#limitations).

</details>

<details>
<summary><b>Data, sources and licence</b></summary>

The model reads only the organizer training table. The RNA-seq extension matrices (GEO GSE81965 myotubes,
GSE146023 hepatocytes, GSE245739 CD8+ T cells) inform the exploratory analysis and an optional model head that
is switched off. IRESite, Rfam and the Warm-up records do not enter the model. The MIT [licence](LICENSE)
covers the code only.

</details>

## Documentation

| Page                                           | Contents                                                |
| ---------------------------------------------- | ------------------------------------------------------- |
| [docs/usage.md](docs/usage.md)                 | Commands, options, file formats and outputs             |
| [docs/configuration.md](docs/configuration.md) | Every key of `configs/default.yaml`                     |
| [docs/method.md](docs/method.md)               | The kernel/pool stack and its features                  |
| [docs/ensemble.md](docs/ensemble.md)           | Tree heads, the blend, its calibration and the evidence |
| [docs/validation.md](docs/validation.md)       | Split, scoring, results, limitations and reproduction   |
| [docs/eda_findings.md](docs/eda_findings.md)   | What the training table shows                           |
| [docs/bonus.md](docs/bonus.md)                 | The hepatocyte bonus                                    |
| [docs/development.md](docs/development.md)     | Setup, tests, lint, CI and the repository guard         |

The index with the reading order is [docs/README.md](docs/README.md).

## Quality

CI runs the repository guard over the full history, `ruff check`, `ruff format --check` and the test suite
on Python 3.13. Tests use synthetic data, so CI never sees organizer data. Pre-commit runs ruff and the guard
before each commit.

## License

[MIT](LICENSE). The licence covers the code. The organizers' data is not redistributed.
