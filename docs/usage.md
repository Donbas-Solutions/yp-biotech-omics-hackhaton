# Usage

[Українська](usage.uk.md) · [Documentation index](README.md) · [Project README](../README.md)

This page lists every command, its options, the file formats and the files the commands create.
Run all commands from the repository root with the project environment active
(see [development](development.md#environment)).

## Entry points

| Entry point                      | Purpose                                                            |
| -------------------------------- | ------------------------------------------------------------------ |
| `ires-screen` or `python -m ires_screen` | Command line with the subcommands `train`, `predict` and `evaluate` |
| `python train.py`                | Same as `ires-screen train`                                        |
| `python predict.py`              | Same as `ires-screen predict`                                      |
| `python -m ires_screen.ensemble` | Alias of `train` and `predict` for the ensemble                    |
| `python -m ires_screen.bonus`    | Hepatocyte specialist, see [bonus](bonus.md)                       |
| `scripts/*.py`                   | Checkers and report tools, see [Scripts](#scripts)                 |

`ires-screen` is installed by `pip install -e .`. The wrappers `train.py` and `predict.py` also work
without installing the package.

## Models

`--model-type` selects the model. It is accepted by `train`, `predict` and `evaluate`.

| Value      | Model                                                                           | Default model file               |
| ---------- | ------------------------------------------------------------------------------- | -------------------------------- |
| `ensemble` | Kernel/pool stack blended with the tree heads and the LightGBM heads. Needs ViennaRNA and LightGBM. This is the default. | `models/ires_ensemble.joblib` |
| `base`     | Kernel/pool stack alone                                                         | `models/ires_screen.joblib`      |

## Options shared by all subcommands

| Option             | Default                | Meaning                                                                      |
| ------------------ | ---------------------- | ---------------------------------------------------------------------------- |
| `--config PATH`    | built-in defaults      | YAML file with hyper-parameters, see [configuration](configuration.md)       |
| `--train PATH`     | see below              | Organizer training table (TSV)                                               |
| `--seed N`         | `seed` of the config   | Overrides the global seed. The outer evaluation split stays at 42            |
| `--model-type`     | `ensemble`             | `ensemble` or `base`                                                         |
| `--cache PATH`     | `models/feature_cache` | Cache of ViennaRNA features, keyed by the sequence list (ensemble only)      |

Top-level options go before the subcommand: `-v` or `--verbose` (repeatable) prints progress,
`-q` or `--quiet` prints warnings only, `--version` prints the version.

The training table is looked up in this order: `--train`, the environment variable `IRES_TRAIN_PATH`, the
`data.train_path` key of the config. Relative paths are tried against the working directory and then the
repository root.

## train

Fits the model on the whole training table and saves it.

```shell
python -m ires_screen -v train
python -m ires_screen train --model-type base --model models/base.joblib
```

| Option             | Meaning                                                                               |
| ------------------ | ------------------------------------------------------------------------------------- |
| `--model PATH`     | Output file. The default depends on `--model-type`, see [Models](#models)             |
| `--no-calibration` | Skips the cross-validated calibration step of the kernel/pool stack                   |

The ensemble needs the folding features of every training sequence. They are computed once (about three
minutes) and cached. A whole training run took about 11 minutes on a laptop with the tree features cached. The window features of the
LightGBM heads are computed in the same run.

## predict

Writes a submission CSV for an input file.

```shell
python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv
```

| Option          | Meaning                                                                                       |
| --------------- | --------------------------------------------------------------------------------------------- |
| `--input PATH`  | CSV with the columns `guid` and `sequence` (required)                                         |
| `--output PATH` | Submission CSV to write (required). Refuses to overwrite the input, the model, the config or the training table |
| `--model PATH`  | Trained model. The default depends on `--model-type`                                          |
| `--retrain`     | Ignores a saved model and trains first                                                        |

If the model file does not exist, `predict` trains a model first and saves it. A saved model ignores `--seed`,
`--config` and `--train` and logs a warning; add `--retrain` to apply them. Inference on 430 sequences takes
about 90 seconds, most of it RNA folding.

## evaluate

Runs the nested cluster cross-validation described in [validation](validation.md).

```shell
python -m ires_screen -v evaluate --model-type ensemble --save-oof reports/local/oof_ensemble.csv
```

| Option            | Meaning                                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------------------- |
| `--report PATH`   | Metrics JSON. Default: `reports/local/cv_<model-type>.json`                                               |
| `--save-oof PATH` | Also writes the held-out log2 predictions as `guid,fold,log2_mtubes,log2_tcell,log2_hepa`                 |

`reports/local/` is git-ignored. The committed report is `reports/cv_ensemble.json`.
The ensemble run takes about 23 minutes on 32 vCPUs and the base model about 7 minutes on 8 cores.

## File formats

### Input

A delimited text file with a header. Only two columns are read.

* `guid` and `sequence`, matched by name without regard to case or surrounding spaces, in any position.
* The delimiter may be a comma, a semicolon or a tab. Other columns are ignored.
* Sequences are upper-cased and `U` becomes `T`. Identifiers are read literally, so leading zeros and the
  text `NA` survive.
* `guid` values must be unique.

### Output

A comma-separated file with the header `guid,sequence,rel_mtubes,rel_tcell,rel_hepa`.

* Rows keep the order of the input.
* The three ratio columns are finite and strictly positive, written with 8 significant digits.
* A ratio of 1 means activity equal to the PV IRES. Predictions are clipped to log2 in [-20, 10] before the
  conversion with `2**x`.
* The file is written to a temporary location, read back and compared with the input keys, and only then
  moved to `--output`.

### Training table

Tab-separated, with the columns `guid`, `sequence`, `cluster`, `log2_mtubes`, `log2_tcell`, `log2_hepa` and
optionally `family`. Missing hepatocyte values are empty. See the [data guide](../data/README.md).

### Held-out predictions

`guid,fold,log2_mtubes,log2_tcell,log2_hepa`, one row per training sequence, folds numbered from 1. Values
are log2, not ratios. `scripts/check_cv.py --oof` verifies such a file against the common split.

## Files the commands create

| Path                                  | Created by                    | Notes                                                          |
| ------------------------------------- | ----------------------------- | -------------------------------------------------------------- |
| `models/ires_ensemble.joblib`         | `train`, `predict`            | About 36 MB. Embeds training sequences, never commit it        |
| `models/ires_screen.joblib`           | `train --model-type base`     | The kernel/pool stack alone                                    |
| `models/bonus_hepa.joblib`            | `python -m ires_screen.bonus` | Hepatocyte specialist                                          |
| `models/feature_cache/`               | `train`, `evaluate`, bonus    | ViennaRNA features, keyed by sequence list                     |
| `reports/local/cv_<model-type>.json`  | `evaluate`                    | Local metrics, git-ignored                                     |

A saved model is a pickle. Load only models you trained yourself, in the environment that runs inference.

## Scripts

| Script                             | What it does                                                                                       |
| ---------------------------------- | -------------------------------------------------------------------------------------------------- |
| `scripts/check_submission.py`      | Checks a submission CSV. `--reference INPUT` also compares guids and sequences with the input. `--input-only` checks the organizers' input file. The messages are in Ukrainian |
| `scripts/check_cv.py`              | `--export-folds PATH` writes the common split as `guid,fold`. `--oof PATH` scores an external held-out table |
| `scripts/check_repository.py`      | Fails when the index or, with `--history`, any reachable commit contains organizer data, models or caches |
| `scripts/compare_cv.py`            | Compares two cross-validation reports on matched folds, using aggregates only                       |
| `scripts/evaluate_bonus.py`        | Paired cross-validation of the hepatocyte specialist and the main models                            |
| `scripts/figures.py`               | Draws the figures of the documentation into `docs/assets/`                                          |

## Makefile

`make help` lists the targets.

| Target         | Command                                                                       |
| -------------- | ----------------------------------------------------------------------------- |
| `setup`        | Creates `.venv` with uv and installs the package with the `dev` and `plots` extras |
| `data`         | Clones the organizer repository into `data/raw/` unless it is already there   |
| `lint`         | `ruff check` and `ruff format --check`                                        |
| `format`       | `ruff check --fix` and `ruff format`                                          |
| `test`         | `pytest`                                                                      |
| `cv`           | `evaluate` with `MODEL=ensemble` (default) or `MODEL=base`                    |
| `train`        | `train` with `MODEL=ensemble` or `MODEL=base`                                 |
| `predict`      | `make predict INPUT=benchmark.csv [TEAM=Name] [MODEL=base]` writes `submission_<TEAM>.csv` |
| `clean`        | Removes caches and build output, keeps data and models                        |
