# Method

[Українська](method.uk.md) · [Documentation index](README.md) · [Ensemble](ensemble.md) · [Validation](validation.md)

The submitted model is an [ensemble](ensemble.md) of three models. This page describes the first one, the
kernel/pool stack, and the features it reads. The tree heads, the LightGBM heads, the blends and the calibrations
of the ensemble are on the [ensemble page](ensemble.md). Scores are on the [validation page](validation.md).

## Overview

The kernel/pool stack predicts log2 activity relative to the PV IRES for each cell type. It works in two levels.
Level 1 has two experts that look at the sequence in different ways. Level 2 combines their predictions with a
few global features.

```mermaid
flowchart TB
    S[Sequence] --> B["3 basic features<br/>length, GC, ATG count"]
    S --> K["Spectrum-kernel ridge<br/>6-mers, cosine to the power 3"]
    S --> P["Assay-pool model<br/>basic features, 1 to 3-mer frequencies,<br/>63 element descriptors, neighbour votes"]
    K --> L2["Level 2<br/>gradient boosting per cell type"]
    P -->|expected pool offsets| L2
    B --> L2
    S --> A["Actives-only head<br/>kernel ridge on log2 above 0"]
    L2 --> M["Blend with the actives-only head<br/>small weight chosen out of fold"]
    A --> M
    M --> C["Calibration<br/>one shared slope, one intercept per cell type"]
    C --> O["log2 prediction"]
```

The level-1 predictions that train level 2 are out of fold: an inner cluster-grouped cross-validation
(`cv.inner_splits`) predicts each training row with a model that has not seen its cluster. Level 2 therefore
learns from predictions of the same quality it will receive on new sequences.

## Features

| Group                       | Size | Content                                                                                      | Code                                                         |
| --------------------------- | ---: | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Basic                       |    3 | Length in kb, GC fraction, number of ATG triplets divided by 10                              | [`features/basic.py`](../src/ires_screen/features/basic.py)  |
| k-mer counts and frequencies |  4^k | Every k-mer in a fixed index space: 6-mer counts for the kernel, 1- to 3-mer frequencies for the pool classifier. Windows with ambiguous bases are skipped | [`features/kmers.py`](../src/ires_screen/features/kmers.py)  |
| Sequence-element descriptors |  63 | Length-window flags, AUG position and Kozak context, longest pyrimidine, C and A runs, the best 20-nt pyrimidine window, densities of motifs of IRES trans-acting factors, composition of the first and last 100 nt | [`features/motif.py`](../src/ires_screen/features/motif.py) |

Length is a feature on purpose. It identifies the assay pool of a sequence, which carries most of the variance
outside the active sequences (see [data analysis](eda_findings.md#the-inactive-background-is-a-staircase-of-assay-pools)).

## Level 1

### Spectrum-kernel ridge

[`SpectrumKRR`](../src/ires_screen/models/kernel.py) is kernel ridge regression with the kernel

```text
K(a, b) = cos(kmers(a), kmers(b)) ** power
```

on counts of 6-mers (`kernel.k`, `kernel.power`, `kernel.lam`). Raising a positive semi-definite kernel to a
power keeps it positive semi-definite, so `K + lam * I` can always be solved. Each cell type is fitted
separately, which lets the 88 rows without a hepatocyte value drop out of that column only. The expert behaves
like a homology search: a sequence is predicted from its closest relatives in the training table.

### Assay-pool model

[`PoolModel`](../src/ires_screen/models/pools.py) predicts the assay background of a sequence.

1. **Discover the pools.** Among rows below log2 -1.5 in both myotubes and T cells, DBSCAN
   (`pools.eps`, `pools.min_samples`) clusters the points in (myotubes, T cells) space. Each cluster is a
   background level. The clusters are found again on the training part of every split.
2. **Classify sequences into pools.** A gradient-boosting classifier reads the basic features, the 1- to
   3-mer frequencies and the 63 element descriptors. It also reads neighbour votes: the pool labels of the six most
   similar training sequences (6-mer cosine similarity raised to the power 10) and how similar the best
   neighbours are. During training the neighbours of a row exclude its own cluster, which mimics inference on
   clusters the model has not seen.
3. **Output expected offsets.** The class probabilities weight the mean log2 of each pool in each cell type.
   The weighted sum is the offset that level 2 receives.

Multiclass boosting without regularisation sometimes collapsed to one class when the features separated the
pools almost perfectly. `pools.l2_regularization` removes this in the tested folds, and the model retries a
fit with a training accuracy below `pools.min_train_accuracy` using ten times the penalty and half the learning
rate, with a warning if that also fails.

Grouped cross-validation on pool members gave a top-1 pool accuracy of 79.5 % with neighbour votes and 73 %
without them. Without length as a feature it was 31.5 % (see [data analysis](eda_findings.md)).

## Level 2

[`TwoLevelRegressor`](../src/ires_screen/models/stack.py) fits one `HistGradientBoostingRegressor` per cell type
(`stack.*`) on the basic features, the pool offsets and the kernel predictions.

## Actives-only head

One regressor over all rows is dominated by the spread of the inactive sequences, so it says little about the
order within the actives, which S2 and S3 measure. [`ActiveHead`](../src/ires_screen/models/active.py) is a
spectrum-kernel ridge model per cell type trained on rows with log2 above zero only.
[`ActiveFusion`](../src/ires_screen/fusion.py) blends it into the level-2 output:

```text
(z(level 2) + weight * z(active head)) * sd(level 2) + mean(level 2)
```

The z-scores use out-of-fold statistics. The weight comes from `active.weight_grid`. A non-zero weight must beat
weight zero by `active.min_gain` points on out-of-fold predictions, otherwise the head is not used. In the
nested cross-validation the chosen weight ranged from 0 to 0.1.

## Calibration

[`calibration.py`](../src/ires_screen/calibration.py) maps the prediction of the stack to log2 with one slope
shared by all cell types and one intercept per cell type. S1, S2 and S4 do not change under a shared positive
slope within one fitted map. S3, the RMSE among actives, does. The slope is chosen from `calibration.slope_grid`
for S3 on out-of-fold predictions. In the ensemble the raw score of the stack, before this step, enters the
blend and the blend has its own calibration, see [ensemble](ensemble.md#calibration).

## What the model does not use

* The RNA-seq matrices (GEO GSE81965 myotubes, GSE146023 hepatocytes, GSE245739 CD8+ T cells). With three cell
  types a cell descriptor takes three distinct values, and the separate regressors already capture
  cell-specific effects. An optional tree head that reads them exists and is switched off.
* IRESite, Rfam and the Warm-up records. They have no measurements relative to PV in these three cell types.
* Augmentation. Training uses the organizer table as it is.

## Code map

| Component                  | Module                                                       |
| -------------------------- | ------------------------------------------------------------ |
| Fit, predict, save, load   | [`pipeline.py`](../src/ires_screen/pipeline.py)              |
| Kernel ridge               | [`models/kernel.py`](../src/ires_screen/models/kernel.py)    |
| Pool discovery and classifier | [`models/pools.py`](../src/ires_screen/models/pools.py)   |
| Level-2 stack              | [`models/stack.py`](../src/ires_screen/models/stack.py)      |
| Actives-only head          | [`models/active.py`](../src/ires_screen/models/active.py)    |
| Blend of the head          | [`fusion.py`](../src/ires_screen/fusion.py)                  |
| Calibration                | [`calibration.py`](../src/ires_screen/calibration.py)        |
| Cluster-grouped folds      | [`cv.py`](../src/ires_screen/cv.py)                          |
