# Ensemble

[Українська](ensemble.uk.md) · [Documentation index](README.md) · [Method](method.md) · [Validation](validation.md)

The ensemble is the submitted model. It blends three models: the [kernel/pool stack](method.md), the tree heads
and the LightGBM heads. The first two are averaged and calibrated, then the result is blended with the LightGBM
heads and calibrated again. `python predict.py` loads `models/ires_ensemble.joblib` or trains it on the first run.
`--model-type base` selects the kernel/pool stack alone.

```mermaid
flowchart LR
    S[Sequence] --> A["Kernel/pool stack<br/>raw score, before its own calibration"]
    S --> T["Tree heads<br/>on 89 features and ViennaRNA structure"]
    S --> L["LightGBM heads<br/>on 1,440 k-mer, motif and folding features"]
    A -->|"z-score with out-of-fold mean and SD"| B["First blend<br/>0.5 stack + 0.5 trees"]
    T -->|"z-score with out-of-fold statistics"| B
    B --> C["First calibration<br/>centre on training actives, shrink by beta"]
    C -->|"one shift and scale"| D["Second blend<br/>0.5 + 0.5"]
    L -->|"one shift and scale"| D
    D --> E["Second calibration<br/>centre on training actives, shrink by beta"]
    E --> R["log2 prediction"]
```

## Why three models

The models make different errors. The kernel/pool stack models the assay background, which carries the differences
between cell types (S4). The tree heads rank the active myotube sequences better: their AUPRC in myotubes is 0.551
against 0.509 for the stack. Averaging their z-scored out-of-fold scores gains 1.2 points over the better model in
the nested cross-validation, spread over S1, S2 and S4. The LightGBM heads fit the log2 level of every cell type
directly from k-mer composition, motifs and folding energy. Blended with the other two they add 0.5 points,
almost all of it in S4.

## Tree heads

[`ires_screen.trees`](../src/ires_screen/trees/model.py) fits tree ensembles per cell type on 89 features computed
from the sequence alone.

| Feature group | Content                                                                                           |
| ------------- | ------------------------------------------------------------------------------------------------- |
| Composition   | Length, GC content, nucleotide and dinucleotide summary statistics                                |
| Motifs        | Pyrimidine tracts, AUG context, GNRA loops and other IRES-related elements, plus end regions      |
| Structure     | ViennaRNA minimum free energy and partition function, base-pair probability profile, helix and loop statistics of the minimum free energy structure |

Two groups of heads are fitted, each with gradient boosting (three seeds) and a random forest:

* `full` heads see the whole log2 range. They keep the structure below the PV reference that separates the
  cell types.
* `clip` heads see log2 clipped at `trees.clip_low` (-1). They spend their capacity on the region around and above
  the reference, which improves the ranking and the magnitude of actives.

The heads are z-scored with out-of-fold statistics from `trees.inner_folds` cluster-grouped folds and averaged
with the weights `trees.weight_full` and `trees.weight_clip`. A third kind of head, a multi-task model over
(sequence, cell type) rows described by ITAF expression from the RNA-seq extension, exists but is switched off, so
the ensemble does not read the RNA-seq files. Folding dominates the cost, so the features are cached by sequence
list in `models/feature_cache` (the cache key includes a feature version).

## LightGBM heads

[`ires_screen.lgbm`](../src/ires_screen/lgbm/model.py) fits one LightGBM regressor per cell type on the measured
rows, with the squared loss on the log2 ratio and no clipping. The features are in
[`features.py`](../src/ires_screen/lgbm/features.py), 1,440 columns computed from the sequence alone.

| Feature group | Columns | Content                                                                                                |
| ------------- | ------: | ------------------------------------------------------------------------------------------------------ |
| k-mers        |   1,366 | Frequencies of all k-mers for k = 1 to 5, length and GC fraction                                       |
| Motifs        |      63 | AUG and Kozak context, pyrimidine tracts, counts of short IRES motifs, composition of both 100 nt ends |
| Windowed fold |      11 | Minimum free energy of 100 nt windows and its z-score against three composition shuffles               |

The shuffles of the windowed fold are seeded by the sequence, so a sequence gets the same features at training and
at inference. The features and the hyper-parameters (`lgbm:` in the configuration) come from the team's experiment
branch with LightGBM baselines. The port reproduces its k-mer, motif and folding features to the last digit when the
shuffles use its seeds. One of three variants of that branch was chosen after seeing results, see the caveats.

Each booster trains on one thread and the boosters run in parallel across cores, which keeps every fit
deterministic. The same cluster-grouped inner folds as in the tree heads (`lgbm.inner_folds`) give the
out-of-fold scores for the blend.

## Blend

The first blend is `(1 - w) * z(stack) + w * z(trees)` with `w = ensemble.weight_trees = 0.5`. Both inputs are
z-scored with statistics of their out-of-fold predictions, so the blend does not depend on the arbitrary scale of
either model. The stack contributes its raw score, which is the level-2 output with the actives-only head, before
the stack's own calibration.

The second blend is `(1 - v) * z(first) + v * z(lightgbm)` with `v = ensemble.weight_lgbm = 0.5`. Here `first` is
the calibrated log2 output of the first blend and `lightgbm` is the raw log2 output of the heads. Each input gets one
shift and one scale for all cell types, from its out-of-fold predictions on the training table. One shift and scale
keep the ranking inside each cell type and the differences between cell types of that input, so the member with
the larger spread does not dominate. The blend is then rescaled to unit standard deviation. Setting
`weight_lgbm` to zero removes the heads and returns the first blend.

## Calibration

One rule maps a blend to log2, once after each blend:

```text
log2 prediction = kappa + beta * sd * (u - centre)
```

* `centre` is the mean blended score of the training actives, per cell type. Predictions for actives are
  therefore centred on the mean log2 of the training actives, `kappa`.
* `beta` is one factor for all cell types, chosen from a grid on out-of-fold predictions for S3.
* In the first calibration `sd` is the standard deviation of log2 in each cell type. In the second it is one value
  for all cell types, the spread of the first calibrated output, because that output already carries the
  cell-type scales. The grid of `beta` is wider there (0.1 to 1.5), since the optimum sits near one.
* S1, S2 and S4 depend only on ranks and on a common scale of the pairwise differences, so `beta` costs nothing
  there.

## Evidence

Protocol `nested_cluster_v2`, see [validation](validation.md#protocol). Every outer training part refits the
stack, the tree heads, the LightGBM heads and both blend calibrations. Report:
[`reports/cv_ensemble.json`](../reports/cv_ensemble.json).

| Model                                                             |     Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
| ----------------------------------------------------------------- | --------: | ------: | ------: | ------: | ------: |
| Kernel/pool stack, calibrated in each fold                        |     36.37 |   13.85 |    6.59 |    0.00 |   15.93 |
| Tree heads, calibrated in each fold                               |     35.28 |   13.83 |    6.45 |    0.00 |   15.00 |
| LightGBM heads, uncalibrated                                      |     35.90 |   13.61 |    6.23 |    0.00 |   16.05 |
| Stack and tree heads (the first blend, calibrated in each fold)   |     37.55 |   14.23 |    7.16 |    0.00 |   16.15 |
| **Ensemble, calibrated in each fold (primary)**                   | **38.05** |   14.27 |    7.21 |    0.00 |   16.57 |
| Ensemble without the second calibration (diagnostic)              |     38.34 |   14.28 |    7.22 |    0.00 |   16.84 |
| Ensemble, one calibrator over all pooled predictions (diagnostic) |     38.39 |   14.28 |    7.22 |    0.05 |   16.84 |

* The fold totals are 38.9, 38.3, 39.2, 41.0 and 39.1 (mean 39.28, SD 1.01). The first blend scored 38.5, 37.2,
  39.1, 41.2 and 39.2 in the same folds, so the LightGBM heads raised three folds (by 0.4, 1.1 and 0.1) and
  lowered two (by 0.2 and 0.1).
* The pooled gain of the LightGBM heads is 0.50 points in the primary row, 0.68 without the second calibration
  and 0.18 against the single-calibrator score of the first blend (38.21). It comes from S4 (+0.42 in the
  primary row), while S1 and S2 move by less than 0.1. The first blend is reproduced to the last digit by the
  same run (37.55).
* The primary row fits a separate calibration map in every fold. The maps shift the offsets between folds and
  lower the ranks of the pooled predictions, which costs 0.29 points here. A single deployed model has one map,
  so the diagnostic rows are closer to what one model scores on one held-out set. The primary row is the
  conservative estimate.
* S3 stays at zero with the official thresholds. The RMSE among actives is 0.673, 0.701 and 0.387 against
  thresholds of 0.491, 0.698 and 0.386. T cells and hepatocytes miss by 0.003 and 0.001, and the single
  calibrator earns 0.05 points there.
* The numbers come from a Linux run. The kernel/pool stack alone scores 36.29 on macOS against 36.37 on Linux, so
  platform arithmetic moves a total by about 0.1.

The ensemble numbers of 37.8 to 37.9 in earlier team notes came from a single pooled calibrator over an older
kernel/pool version. The table above supersedes them.

To reproduce (about 23 minutes on 32 vCPUs, longer on a laptop):

```shell
python -m ires_screen -v evaluate --model-type ensemble
```

### Caveats for the benchmark

* The design of all three models and both blend weights were chosen on the same 1,686 rows. The first weight has
  a flat optimum (0.25, 0.5 and 0.75 gave 37.6, 37.8 and 37.3 in an earlier check on an older kernel/pool
  version). The second weight was not tuned in the nested cross-validation. It was picked among a few candidates in
  an offline blend of stored predictions before the heads became part of the pipeline, so the estimate above
  carries that choice.
* The LightGBM features were picked after seeing results. The experiment branch compared three variants, and the one
  used here (k-mers, motifs and windowed folding) was singled out afterwards. A second outer split (seed 43),
  evaluated before the integration and outside the committed report, gave the same direction: 36.74 for the
  first blend and 37.60 with the heads, a gain of 0.86. That check reuses the same rows and the same variant choice,
  so it shows that the gain does not depend on one split, not that it is free of selection.
* The gain is about one standard deviation of the fold totals or less. It is a small, probable improvement, not a
  proven one. Its main part is S4, which is the block that depends most on the assay background levels (see
  [validation](validation.md#cell-type-differences)); on a benchmark drawn from other pools it can shrink.
* The organizers' leaflet defines R_hi on the benchmark itself. Its constants are lower than the RMSE of random
  draws from the training table, so the benchmark actives probably lie closer to their mean.
* A hold-out of whole families was run only for the tree heads (25.0 of 75), not for the blend.

## Operational notes

* Inference takes about two minutes for 430 sequences on a laptop (112 seconds measured), most of it
  RNA folding and the windowed folding of the LightGBM features. Final training took about 11 minutes on the same
  laptop with the tree features cached, plus about three minutes to fold the training sequences the first time.
* LightGBM needs the OpenMP runtime of the system, see [development](development.md#environment).
* `models/ires_ensemble.joblib` is a pickle tied to the Python and library versions of `environment.yml`. Train it
  in the environment that runs inference. A model trained on Linux and loaded on macOS with the same pins
  predicted within 0.006 log2 of the native model, because ViennaRNA differs in the last digits across platforms.
* Predictions are clipped to log2 in [-20, 10]. The clip does not bind on the training range.
* Settings are the `trees:`, `lgbm:` and `ensemble:` sections of
  [`configs/default.yaml`](../configs/default.yaml), see [configuration](configuration.md#trees).
