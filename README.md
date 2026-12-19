# ires-screen

[Українська версія](README.uk.md)

In-silico screening of **IRES activity relative to the PV IRES** in three cell types (myotubes,
CD8+ T cells, hepatocytes), for circular-RNA design.
KSE Winter Omics Hackathon 2026, YP Biotech / Yuria-Pharm track *"Finding New IRES Elements for
Circular RNA"*. Team: **Donbas Solutions**.

Input: a CSV with `guid,sequence`. Output: `submission_<Team>.csv` with the ratios
`rel_mtubes, rel_tcell, rel_hepa` (finite, strictly positive; scoring is on log2).

[Warm-up report](warmup/README.md) · [Data](data/README.md) · [CSV validation](docs/SUBMISSION.md) · [Submission checklist](docs/MANUAL.md)

The Warm-up report covers a separate dataset. The main model uses only the organizer training table.

## Quick start

Run commands at the repository root. In PowerShell without Make, set `$env:IRES_TRAIN_PATH` as described in the [data guide](data/README.md) in place of `make data`.

```bash
# 1. environment (pinned)
conda env create -f environment.yml
conda activate ires-screen
python -m pre_commit install
# Alternative with uv in Bash — make setup && source .venv/bin/activate

# 2. data: organizer files are not redistributable and are not in this repo (see data/README.md)
make data                                     # or: export IRES_TRAIN_PATH=/path/to/WinOmicsHack_YP_IRES_train.tsv

# 3. checks
python -m pytest
python -m ires_screen -v evaluate --report reports/cv_metrics.json

# 4. train once and predict (predict.py trains by itself when no saved model exists)
python train.py                               # -> models/ires_screen.joblib (not tracked)
python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv
python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv
```

`python predict.py` is equivalent to `ires-screen predict`. All randomness is seeded (`seed: 42` in
`configs/default.yaml`, `--seed` to override); training is deterministic for fixed library
versions, which `environment.yml` pins. Training with calibration takes about 1.5 minutes on a laptop
(8 CPUs, no GPU); predicting a few hundred sequences takes seconds.

When a saved model exists, `predict.py` reports its settings. Use `--retrain` to apply new training options.

## Results (cluster-grouped 5-fold CV on the training table)

**36.33/75** in local cross-validation with the official thresholds. The hidden benchmark score is unknown.
The [CV report](reports/cv_metrics.json) identifies this result as `all_calibrated_leaflet_rhi`.

| Primary CV | Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
|---|---:|---:|---:|---:|---:|
| Calibrated, all rows | **36.33** | 13.85 | 6.17 | 0.00 | 16.31 |

The calibrator used the same pooled out-of-fold predictions and labels for fitting and scoring.
This can make the estimated S3 benefit optimistic. With the official thresholds S3 is zero
both before and after calibration.

### Experimental comparisons

These totals use an S3 reference computed separately on each evaluation set.

| Model / subset | Total | S3 / 15 |
|---|---:|---:|
| Raw, all rows | 36.33 | 0.00 |
| Calibrated, all rows | 37.19 | 0.86 |
| Calibrated, Picornaviridae only | 33.00 | 0.71 |

Reference points from early prototypes (scripts not part of this repo): constant predictor 0;
ridge on k-mers about 22; spectrum-kernel ridge 23.5; gradient boosting on `[length, GC, #ATG]`
alone 33.7 - i.e. length and composition alone already give most of the score. Full output:
`reports/cv_metrics.json`.

**Read this table with the limitations below in mind: most of the score is explained by the assay
pool structure, not by IRES sequence features.**

## Method

```
sequence ──┬─ spectrum-kernel ridge (6-mers, cos^3) ──────────┐ level-1 experts, out-of-fold
           ├─ pool model: expected background offsets ────────┤ (inner cluster-grouped CV)
           └─ [length, GC, #ATG] ─────────────────────────────┤
                                                              ▼
                           gradient boosting, one per cell type (level 2)
                                                              ▼
                  common-slope affine calibration (shared slope, per-cell intercept)
                                                              ▼
                              log2 prediction  ->  2**x  ->  ratio
```

* **Pool model** (`models/pools.py`): the "inactive" sequences sit on about 18 discrete background
  levels set by length and by sub-library (see `docs/eda_findings.md`,
  `reports/figures/pools.png`). Pools are discovered by DBSCAN on training rows only (no leakage)
  and classified from length/GC/ATG/1-3-mer frequencies plus **neighbour votes** (pool labels of
  the most similar training sequences; a row's own cluster is excluded while training). The
  booster is L2-regularised and guarded against the rare collapse of multiclass boosting. Pool
  top-1 accuracy in grouped CV: 79.5 % (73 % without votes). The probability-weighted pool means
  become features.
* **Spectrum-kernel ridge** (`models/kernel.py`): homology-style expert (similar sequences, similar
  activity); fixed 4^k index space so it works out of sample.
* **Stacker** (`models/stack.py`): `HistGradientBoostingRegressor` per cell type on
  `[basic features, level-1 outputs]`; level-1 outputs used for training are out-of-fold.
* **Calibration** (`calibration.py`): S1, S2 and S4 are invariant to `y -> a_cell + s * y` with a
  *common* slope `s`, S3 is not, so a grid-searched shared slope (0.20 in the reported CV) shrinks
  the over-spread predictions towards the mean of the actives. Per-cell slopes would break S4 and
  are not used.

### Validation

`StratifiedGroupKFold` grouped by identity `cluster` (the benchmark is split by cluster, so random
splits would leak homologs), stratified by activity pattern x Picornaviridae, `shuffle=True`, fixed
seed. The whole two-level model including the inner folds is re-fit inside every outer fold;
calibration is fit on out-of-fold predictions. Metrics are the leaflet's S1-S4, computed on pooled
out-of-fold predictions, plus a Picornaviridae-only report.

### Descriptors strategy

Current model: sequence-only descriptors (k-mer spectrum, length, GC, #ATG, pool offsets). Cell
type enters only through separate output heads. The RNA-seq extension (GSE81965, GSE146023,
GSE245739) is used for **interpretation** so far: UNR/CSDE1 and HNRNPA1, known PV-IRES trans-acting
factors, are barely expressed in hepatocytes, which fits the unusual hepatocyte regime
(`docs/eda_findings.md`). Using ITAF expression as explicit cell-type descriptors is on the roadmap
and will only be kept if CV improves.

### Augmentation strategy

None in the submitted model so far: only the organizer training table is used, and no external
sequences. Planned (see `docs/roadmap.md`): public viral homologs for MSA-based features, every
source to be listed here with accession and how it enters training.

## Limitations and failure modes

1. **Assay-pool artifact.** A large part of the variance is a length-dependent staircase of
   background levels (about 4.4 log2 units in myotubes, more than the signal of actives). The model
   exploits it (length is a feature), and cross-validated scores are inflated relative to
   biological IRES prediction. If the benchmark has a different pool/length mix, scores will drop.
2. **Weak ranking among actives** (CV Spearman about 0.15 mtubes / 0.37 tcell / 0.51 hepa), so S2
   and S3 are low; S3 on the benchmark can be near 0 because the leaflet's R_hi constants are small.
3. **Almost all myotube/T-cell actives are Picornaviridae.** The model has little to say about
   truly novel IRES types; unseen families fall back to background-level predictions.
4. **Predictions are rank- and difference-calibrated, not absolute ratios.** The calibration slope
   shrinks predictions on purpose to optimise S3; do not interpret the ratios quantitatively.
5. **Hepatocyte ratios may be inflated by a weak PV reference** (hypothesis; see EDA).
6. **Out-of-vocabulary input.** Sequences with ambiguous bases are handled (windows skipped);
   sequences much shorter/longer than the training range (300-1000 nt) are extrapolation.
7. Small data (1,686 sequences, 1,522 clusters): CV standard errors are large; differences of a
   point or two between variants are within noise.

## Repository layout

```
configs/default.yaml        all hyper-parameters (mirrors src/ires_screen/config.py; tested)
data/                       README only; organizer data is never committed
docs/                       eda_findings.md, roadmap.md (+ Ukrainian *.uk.md; same for README and data/)
models/                     trained artifacts (git-ignored: they embed training sequences)
reports/                    cv_metrics.json and figures/ (tracked); bulky outputs ignored
warmup/                     report, summary tables, plot and source audit
scripts/check_submission.py  CSV validation against the input file
scripts/eda_figures.py      regenerates the EDA figures
src/ires_screen/            package: data, cv, scoring, features/, models/, calibration, pipeline, cli
tests/                      pytest (synthetic data; real-data checks skip when data is missing)
predict.py, train.py        thin entry points (also: `ires-screen {train,predict,evaluate}`)
environment.yml             pinned conda environment;  pyproject.toml: package metadata and tooling
```

Run `python scripts/check_repository.py --history` in a full clone before migration.
The local hook checks paths in the Git index. CI also checks earlier paths reachable from HEAD.

Development: `make lint`, `make test`, `make format`; pre-commit hooks (ruff, whitespace, a guard
that blocks organizer data and model files from being committed); GitHub Actions CI runs lint and
tests on synthetic data only.

## Data, licence and citations

* Training data: organizer-provided MPRA table from YP Biotech (not redistributed here).
* Extension RNA-seq: NCBI GEO series **GSE81965** (myotubes), **GSE146023** (hepatocytes) and
  **GSE245739** (CD8+ T cells) via the organizers' count matrices.
* Code: MIT (see `LICENSE`); the data are not covered by it.
