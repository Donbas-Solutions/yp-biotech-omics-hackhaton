# Ensemble

[Українська](ensemble.uk.md) · [Documentation index](README.md) · [Method](method.md) · [Validation](validation.md)

The ensemble is the submitted model. It blends the [kernel/pool stack](method.md) with a second model, the tree
heads, and calibrates the blend once. `python predict.py` loads `models/ires_ensemble.joblib` or trains it on
the first run. `--model-type base` selects the kernel/pool stack alone.

```mermaid
flowchart LR
    S[Sequence] --> A["Kernel/pool stack<br/>raw score, before its own calibration"]
    S --> T["Tree heads<br/>on 89 features and ViennaRNA structure"]
    A -->|"z-score with out-of-fold mean and SD"| B["Blend<br/>0.5 stack + 0.5 trees"]
    T -->|"z-score with out-of-fold statistics"| B
    B --> C["Calibration<br/>centre on training actives, shrink by beta"]
    C --> R["log2 prediction"]
```

## Why two models

The two models make different errors. The kernel/pool stack models the assay background, which carries the
differences between cell types (S4). The tree heads rank the active myotube sequences better: their AUPRC in
myotubes is 0.551 against 0.509 for the stack. Averaging their z-scored out-of-fold scores gains 1.2 points over the
better model in the nested cross-validation, spread over S1, S2 and S4.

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

## Blend

The blend is `(1 - w) * z(stack) + w * z(trees)` with `w = ensemble.weight_trees = 0.5`. Both inputs are z-scored
with statistics of their out-of-fold predictions, so the blend does not depend on the arbitrary scale of either
model. The stack contributes its raw score, which is the level-2 output with the actives-only head, before the
stack's own calibration.

## Calibration

One rule maps the blend to log2:

```text
log2 prediction = kappa + beta * sd * (u - centre)
```

* `centre` is the mean blended score of the training actives, per cell type. Predictions for actives are
  therefore centred on the mean log2 of the training actives, `kappa`.
* `beta` is one factor for all cell types, chosen from a grid on out-of-fold predictions for S3.
* S1, S2 and S4 depend only on ranks and on a common scale of the pairwise differences, so `beta` costs nothing
  there.

## Evidence

Protocol `nested_cluster_v2`, see [validation](validation.md#protocol). Every outer training part refits the
stack, the tree heads and the blend calibration. Report: [`reports/cv_ensemble.json`](../reports/cv_ensemble.json).

| Model                                                              |     Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
| ------------------------------------------------------------------ | --------: | ------: | ------: | ------: | ------: |
| Kernel/pool stack, calibrated in each fold                         |     36.37 |   13.85 |    6.59 |    0.00 |   15.93 |
| Tree heads, calibrated in each fold                                |     35.28 |   13.83 |    6.45 |    0.00 |   15.00 |
| **Ensemble, calibrated in each fold (primary)**                    | **37.55** |   14.23 |    7.16 |    0.00 |   16.15 |
| Ensemble, one calibrator over all pooled predictions (diagnostic)  |     38.21 |   14.24 |    7.26 |    0.11 |   16.59 |

* The fold totals are 38.5, 37.2, 39.1, 41.2 and 39.2 (mean 39.04, SD 1.45).
* The primary row fits a separate calibration map in every fold. The maps shift the offsets between folds and
  lower the ranks of the pooled predictions. A single deployed model has one map, so the diagnostic row is
  closer to what one model scores on one held-out set. The primary row is the conservative estimate.
* S3 stays at zero with the official thresholds. The RMSE among actives is 0.666, 0.699 and 0.386 against
  thresholds of 0.491, 0.698 and 0.386. T cells and hepatocytes miss by less than 0.002, and the single
  calibrator earns 0.11 points there.
* The numbers come from a Linux run. The kernel/pool stack alone scores 36.29 on macOS against 36.37 on Linux, so
  platform arithmetic moves a total by about 0.1.

The ensemble numbers of 37.8 to 37.9 in earlier team notes came from a single pooled calibrator over an older
kernel/pool version. The table above supersedes them.

To reproduce (about 18 minutes on 32 vCPUs, longer on a laptop):

```shell
python -m ires_screen -v evaluate --model-type ensemble
```

### Caveats for the benchmark

* The design of both models and the blend weight were chosen on the same 1,686 rows. The blend weight has a flat
  optimum (0.25, 0.5 and 0.75 gave 37.6, 37.8 and 37.3 in an earlier check on an older kernel/pool version), so the
  risk is small, but the check is not independent evidence.
* The organizers' leaflet defines R_hi on the benchmark itself. Its constants are lower than the RMSE of random
  draws from the training table, so the benchmark actives probably lie closer to their mean.
* A hold-out of whole families was run only for the tree heads (25.0 of 75), not for the blend.

## Operational notes

* Inference takes about 90 seconds for 430 sequences on a laptop, most of it RNA folding. Final training takes about
  three minutes on 16 cores once the features are cached, plus about three minutes to fold the training
  sequences.
* `models/ires_ensemble.joblib` is a pickle tied to the Python and library versions of `environment.yml`. Train it
  in the environment that runs inference. A model trained on Linux and loaded on macOS with the same pins
  predicted within 0.006 log2 of the native model, because ViennaRNA differs in the last digits across platforms.
* Predictions are clipped to log2 in [-20, 10]. The clip does not bind on the training range.
* Settings are the `trees:` and `ensemble:` sections of [`configs/default.yaml`](../configs/default.yaml), see
  [configuration](configuration.md#trees).
