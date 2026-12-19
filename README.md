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

`--model-type base` selects the kernel/pool stack alone (`models/ires_screen.joblib`, no ViennaRNA needed).
`python -m ires_screen.ensemble {train,predict}` is an alias of the default commands.
The local validation below and `make cv` concern the kernel/pool stack; the ensemble figures are in
[docs/ensemble.md](docs/ensemble.md).

## Hepatocyte bonus

The [bonus guide](docs/bonus.md) covers the separate hepatocyte model, the paired comparison
with the main models and CSV export. With the environment and training path set as above, run
`python -m ires_screen.bonus train`. The specialist reads only `rel_hepa` as its label.

## Local validation

The model and its calibrator are fitted without the held-out clusters in each of five folds.
**36.29/75** with the official thresholds (seed 42; 36.61 with seed 7). The same protocol gives
35.74 and 35.73 without the element descriptors and the actives-only head. The fold spread is
about 1.5 points, and the hidden benchmark score is unknown. The earlier **36.33/75** used
pooled calibration and a different split, so it is not comparable.

[Historical CV report](reports/cv_metrics.json) · [Exploratory analysis](docs/eda_findings.md) · [Slides (Ukrainian, open locally)](docs/presentation.uk.html)

The main model uses the organizer table only. IRESite is optional for Warm-up.
No IRESite records were used. Its effect on the score is unknown. The [MIT licence](LICENSE) covers code only.
