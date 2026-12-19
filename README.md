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

On the first run, `predict.py` trains automatically. Subsequent runs reuse `models/ires_screen.joblib`.
Pass `--retrain` after changing the training data or settings. Keep data, models and submissions local.

## Local validation

The current version holds out complete clusters from both fitting and calibration in five folds.
**36.33/75** is the earlier score with pooled calibration. The splits differed. A full score for the
new validation protocol and the hidden benchmark score are pending.

[Historical CV report](reports/cv_metrics.json) · [Exploratory analysis](docs/eda_findings.md) · [CSV checks (Ukrainian)](docs/SUBMISSION.md) · [Team checklist (Ukrainian)](docs/MANUAL.md) · [Slides (Ukrainian, open locally)](docs/presentation.uk.html)

The main model uses the organizer table only. IRESite is optional for Warm-up.
No IRESite records were used. Its effect on the score is unknown. The [MIT licence](LICENSE) covers code only.
