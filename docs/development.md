# Development

[Українська](development.uk.md) · [Documentation index](README.md) · [Usage](usage.md)

How to set the project up, test it, check it and change it.

## Environment

The project targets Python 3.13 and pins every library in [`environment.yml`](../environment.yml).

```shell
conda env create -f environment.yml
conda activate ires-screen
```

The last entry of the file installs the package in editable mode, so run the command from the repository root.
The same works with micromamba. Without Conda, `make setup` creates `.venv` with uv and installs the package
with the `dev` and `plots` extras. `pyproject.toml` holds the lower bounds of the dependencies, and
`environment.yml` holds the exact versions.

| Library         | Pinned version |
| --------------- | -------------- |
| numpy           | 2.5.5          |
| pandas          | 3.1.2          |
| scipy           | 1.18.1         |
| scikit-learn    | 1.10.0         |
| joblib          | 1.6.0          |
| ViennaRNA       | 2.8.0          |
| lightgbm        | 4.7.0          |
| matplotlib      | 3.11.2         |

ViennaRNA is a core dependency because the ensemble folds every sequence. LightGBM needs the OpenMP runtime of the
system: `brew install libomp` on macOS and `libgomp1` on Debian-based Linux (the Python wheels do not bring it).
Use the same environment to train and to predict, since a saved model is a pickle (see
[ensemble](ensemble.md#operational-notes)).

## Tests

```shell
python -m pytest
python -m pytest tests/test_scoring.py -q
python -m pytest -m "not slow"
python -m pytest --cov
```

* The suite has 168 tests and takes about four minutes. Three tests of the nested cross-validation of the ensemble
  carry the `slow` marker and take more than half of that time, so `-m "not slow"` gives a quick run.
* Tests use a synthetic table from `tests/conftest.py`, so they run without organizer data and CI never sees it.
* Tests that need the organizer table carry the `data` marker and skip themselves when the table is missing.
* `test_config.py` fails when `configs/default.yaml` and the dataclass defaults differ. Add a hyper-parameter to
  both.
* `test_repository.py` and `test_cli.py` cover the repository guard and the command line, including the refusal
  to overwrite inputs.

## Lint and format

```shell
make lint      # ruff check and ruff format --check
make format    # apply the fixes
```

Ruff is configured in `pyproject.toml`: line length 100, the rule sets `E F W I B UP N SIM C4 RUF NPY`.
`X`, `Y` and `K` are allowed as names of matrices and kernels. Only `warmup/archive/build_dataset.py`, a preserved
snapshot from the Warm-up stage, is excluded.

## Pre-commit

```shell
python -m pre_commit install
```

The hooks are the standard whitespace, YAML, TOML and merge-conflict checks, a 1 MB limit on added files, ruff
with `--fix`, ruff format, and the repository guard.

## Repository guard

[`scripts/check_repository.py`](../scripts/check_repository.py) fails when a tracked path matches an ignore rule of
`.gitignore`, even if the file was force-added. The rules cover organizer tables and sequence files (`*.tsv`,
`*.csv`, `*.fasta`, archives, `data/raw/`), trained models (`/models/*`, `*.joblib`, `*.pkl`, except the final `models/ires_ensemble.joblib`) and generated
output (`reports/local/`).

```shell
python scripts/check_repository.py            # the index
python scripts/check_repository.py --history  # every commit reachable from HEAD
```

The reasons are that the organizers' data may not be redistributed without their permission and that models
are derived from the training table. CI runs the guard with `--history` on a full checkout. Two tables are the exceptions
and carry `!` rules: `warmup/composition.csv` and `warmup/feature_stats.csv`, which hold aggregates.

## Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on pushes to `main` and on pull requests.

| Job                | Steps                                                                               |
| ------------------ | ----------------------------------------------------------------------------------- |
| `repository`       | Full checkout, `scripts/check_repository.py --history`, the documentation link test |
| `test (fast)`      | uv environment with Python 3.13, `make lint`, `pytest -m "not slow"`                |
| `test (nested-cv)` | The same environment, `pytest -m slow`                                              |

The `repository` job always runs. The `test` job is skipped when a push or pull request changes only `docs/`,
Markdown files or `LICENSE`, because those files do not change what the tests exercise. A new push to the same
branch cancels the run that is still in progress. The two `test` jobs run in parallel, so the slow tests do not
add to the time of the rest of the suite. CI does not measure coverage, because each job sees only part of the
tests; run `pytest --cov` locally for that.

## Conventions

* Commit messages are one line in the form `type(scope): subject`, for example `feat(cli): write held-out
  predictions with evaluate --save-oof`.
* Documentation is written in English. Each page has a Ukrainian twin with the suffix `.uk.md`. A change to one
  page changes its twin in the same commit.
* Every number in the documentation comes from `reports/cv_ensemble.json` or from a command printed next to it.
* Figures are drawn by `scripts/figures.py` into `docs/assets/` in a light and a dark variant. The script
  rescores the held-out predictions before drawing and stops if they do not reproduce the committed report.
* Organizer data, other trained models and submissions are never committed. The final ensemble is the exception.

## Preparing a submission

1. Train in the environment that will run inference: `python train.py`.
2. Check the input file: `python scripts/check_submission.py --input-only benchmark.csv`.
3. Predict: `python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv`.
4. Check the result against the input: `python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv`.
5. The `rel_hepa` column of that file serves the [bonus](bonus.md) as well.

The final `models/ires_ensemble.joblib` is part of the repository, so `predict.py` needs no training on the machine that runs the benchmark. If the file is missing, the first run trains the model, which takes about eleven minutes on a laptop.
