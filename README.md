# ires-screen

[Українська версія](README.uk.md) · [Method and results](docs/method.md) · [Warm-up](warmup/README.md) · [Data](data/README.md)

**Donbas Solutions · KSE Winter Omics Hackathon 2026 · YP Biotech**

For each `guid,sequence` pair, the model estimates IRES activity relative to the PV reference
in myotubes, CD8+ T cells and hepatocytes. The three output columns contain positive ratios.
A value of 1 means activity equal to the reference.

## Quick start

Run from the repository root with Conda. [environment.yml](environment.yml) installs Python 3.13
and the project. The default [seed](configs/default.yaml) is 42.

```shell
conda env create -f environment.yml
conda activate ires-screen
python -m pre_commit install
python -m pytest
```

Follow the [data guide](data/README.md) to set `IRES_TRAIN_PATH` to the organizer training table.
Place the populated organizer input at `benchmark.csv` or adjust both paths below.
Continue only if each command succeeds.

```shell
python scripts/check_submission.py --input-only benchmark.csv
python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv
python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv
```

`predict.py` and `train.py` use the **ensemble**: the kernel/pool stack blended 50/50 with tree heads on
composition, motif and ViennaRNA structure features ([details](docs/ensemble.md)). On the first run,
`predict.py` trains it automatically and saves `models/ires_ensemble.joblib`; later runs reuse that file.
To prepare it in advance, run `python train.py` (or `make train`). Pass `--retrain` after changing the
training data or settings. Keep data, models and submissions local.

A trained `models/ires_ensemble.joblib` can be copied to another machine that uses the same pinned environment.
Training there takes about 10 minutes on a laptop, and 430 predictions take about 90 seconds.
`--model-type base` selects the kernel/pool stack alone (`models/ires_screen.joblib`).
`python -m ires_screen.ensemble {train,predict}` is an alias of the default commands.

## Repository layout

```
src/ires_screen/      pipeline, ensemble, CLI, scoring, CV, calibration, config
  models/ features/   kernel ridge, pool model, level-2 stack, actives-only head; sequence descriptors
  trees/              tree heads on composition, motif and ViennaRNA structure features
configs/default.yaml  every hyper-parameter (kernel/pool stack, tree heads, ensemble weight)
scripts/              submission and split checkers, bonus comparison, figures
tests/                synthetic-data tests; real-data tests run when data/raw is present
reports/              CV reports; cv_ensemble.json is the current one
docs/                 method, ensemble, bonus, data analysis, slides (Ukrainian twins: *.uk.md)
warmup/               Warm-up stage deliverables
```

## Hepatocyte bonus

The [bonus guide](docs/bonus.md) covers the separate hepatocyte model, the paired comparison
with the main models and CSV export. With the environment and training path set as above, run
`python -m ires_screen.bonus train`. The specialist reads only `rel_hepa` as its label.

## Local validation

The ensemble, both members and the blend calibration are refitted without the held-out clusters in each of
five folds: **37.55/75** with the official thresholds (seed 42, pooled held-out predictions; fold mean 39.04,
SD 1.45). The members score 36.37 (kernel/pool stack) and 35.28 (tree heads) under the same protocol. The fold
spread is about 1.5 points, and the hidden benchmark score is unknown. These figures come from a Linux run;
the same kernel/pool stack scores 36.29 on macOS, so platform arithmetic moves a total by about 0.1. Reproduce with `make cv` (about 18
minutes on 32 vCPUs) or `make cv MODEL=base` for the kernel/pool stack alone (about 7 minutes on 8 cores).

[CV report](reports/cv_ensemble.json) · [Ensemble evidence](docs/ensemble.md) · [Exploratory analysis](docs/eda_findings.md) · [Slides (Ukrainian, open locally)](docs/presentation.uk.html)

The main model uses the organizer table only. IRESite is optional for Warm-up.
No IRESite records were used. Its effect on the score is unknown. The [MIT licence](LICENSE) covers code only.
