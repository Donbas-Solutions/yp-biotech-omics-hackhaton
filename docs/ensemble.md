# Ensemble: kernel/pool stack + tree heads

[Українська версія](ensemble.uk.md) · [Method and results](method.md) · [Main solution](../README.md)

The ensemble is the submitted model. `python predict.py --input benchmark.csv --output submission_Team.csv` trains it on
the first run (or loads `models/ires_ensemble.joblib`, git-ignored). `python train.py` prepares it in advance. It needs
ViennaRNA, which `environment.yml` installs. `--model-type base` selects the kernel/pool stack alone.

## What it is

A 50/50 blend of the z-scored out-of-fold scores of two models:

1. the kernel/pool stack in `ires_screen` (spectrum-kernel ridge and pool model, boosting per cell type, actives-only
   head; the raw score before its own calibration);
2. the tree heads in [`ires_screen.trees`](../src/ires_screen/trees/model.py): gradient boosting (three seeds) and a random forest
   on 89 composition, motif, positional and ViennaRNA structure features, with a "full range" head
   and a head clipped at log2 = -1 (`TreesConfig.clip_low`). The optional head over RNA-seq cell descriptors is off, so the
   ensemble does not read the RNA-seq extension.

The blend is then calibrated by one rule: centre on the mean score of the training actives, then shrink with a common
factor `beta` chosen for S3 (S1, S2 and S4 depend only on ranks, so this is free). All settings are in
[configs/default.yaml](../configs/default.yaml) (`trees:` and `ensemble:`).

## Evidence

Protocol `nested_cluster_v2`: five folds of whole clusters, each outer training part refits everything, including both
members and the blend calibration. Pooled held-out predictions, official thresholds, seed 42.
Report: [reports/cv_ensemble.json](../reports/cv_ensemble.json). The run is on Linux; platform arithmetic moves a total by
about 0.1 (the kernel/pool stack alone gives 36.29 on macOS).

| Model | Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
|---|---:|---:|---:|---:|---:|
| Kernel/pool stack (calibrated in each fold) | 36.37 | 13.85 | 6.59 | 0.00 | 15.93 |
| Tree heads (calibrated in each fold) | 35.28 | 13.83 | 6.45 | 0.00 | 15.00 |
| **Ensemble (primary, calibrated in each fold)** | **37.55** | 14.23 | 7.16 | 0.00 | 16.15 |
| Ensemble, one calibrator over all pooled predictions (diagnostic) | 38.21 | 14.24 | 7.26 | 0.11 | 16.59 |

* Fold mean 39.04 (SD 1.45); fold totals 38.5, 37.2, 39.1, 41.2, 39.2.
* The primary row is the honest estimate: every fold has its own calibration map. Per-fold maps shift the offsets between folds
  and lower the pooled ranks, an artefact that a single model fitted on all rows does not have, so the diagnostic row
  (38.21) is closer to what one deployed model would show on a single held-out set.
* The blend gains 1.2 points over the better member in the primary setting, spread over S1, S2 and S4.
* Why it works: the members are complementary. The pool model gives the assay background (cell-type differences, S4);
  the tree heads rank the myotube actives better (AUPRC 0.551 against 0.509).
* S3 stays at zero with the official thresholds: the RMSE among actives is 0.666 / 0.699 / 0.386 against ceilings of
  0.491 / 0.698 / 0.386. T cells and hepatocytes miss the ceiling by less than 0.002, and the single calibrator
  gets 0.11 points there.

Reproduce (about 18 minutes on a 32-vCPU machine; a laptop needs longer; folding features are cached in `models/feature_cache`):

```shell
python -m ires_screen -v evaluate --model-type ensemble     # or: make cv
```

The ensemble numbers in earlier team notes (37.8 to 37.9) came from a single pooled calibrator over an older kernel/pool
version; the figures above supersede them.

### Caveats on the transfer to the benchmark

* Design choices of both members and the blend weight were made on the same 1,686 rows. The blend weight has a flat optimum
  (0.25, 0.5 and 0.75 gave 37.6, 37.8 and 37.3 in an earlier check on an older kernel/pool version), so the risk is low but not independent evidence.
* The leaflet defines R_hi on the benchmark itself; the constants in it (0.491 / 0.698 / 0.386) sit lower than random
  draws of this table, so the benchmark's actives probably lie tighter around kappa.
* Whole-family hold-out was only run for the tree heads (25.0 of 75), not for the blend.

## Operational notes

* Inference takes about 90 seconds for 430 sequences on a laptop (RNA folding dominates). Final training takes about three
  minutes on 16 cores once the folding features are cached, plus about three minutes of folding.
* `models/ires_ensemble.joblib` is a pickle tied to the Python and library versions in `environment.yml`. Train it in the
  environment that runs inference. A model trained on Linux and loaded on macOS with the same pins gave predictions within
  0.006 log2 of the native ones (ViennaRNA differs in the last digits across platforms).
* Predictions are clipped to log2 in [-20, 10]; the clip never binds on the training range.
