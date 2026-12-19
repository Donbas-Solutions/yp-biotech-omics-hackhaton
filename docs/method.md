# Method and validation results

[Українська версія](method.uk.md) · [Main solution](../README.md) · [Data analysis](eda_findings.md)

## Method

The submitted model is an [ensemble](ensemble.md) of two models. Their z-scored out-of-fold scores are averaged
50/50 and calibrated once.

```
sequence ──┬─ kernel/pool stack (below) ───────────────────────┐
           └─ tree heads: boosting + random forest on 89       ├─ 50/50 blend ─ one calibration ─ 2**x ─ ratio
              composition, motif and ViennaRNA features ───────┘
```

* The [tree heads](../src/ires_screen/trees/model.py) are gradient boosting and a random forest per cell type on
  89 features of composition, motifs, end regions and ViennaRNA structure (MFE, partition function, base-pair
  probabilities, helix and loop statistics).
  A "full range" head and a head clipped at log2 = -1 are averaged. Settings: the `trees:` section of
  [configs/default.yaml](../configs/default.yaml).

The kernel/pool stack in detail:

```
sequence ──┬─ spectrum-kernel ridge (6-mers, cos^3) ──────────┐ level-1 experts, out-of-fold
           ├─ pool model: expected background offsets ────────┤ (inner cluster-grouped CV)
           │    (basic, k-mer and 63 element descriptors)     │
           └─ [length, GC, #ATG] ─────────────────────────────┤
                                                              ▼
                           gradient boosting, one per cell type (level 2)
                                                              ▼
       blend with a kernel model trained on true actives only (small weight, chosen out-of-fold)
                                                              ▼
                  common-slope affine calibration (shared slope, per-cell intercept)
                                                              ▼
                              log2 prediction  ->  2**x  ->  ratio
```

* The [pool model](../src/ires_screen/models/pools.py) estimates the assay background.
  The [plot](../reports/figures/pools.png) shows about 18 levels. DBSCAN identifies them on the
  training portion of each split. Neighbour votes exclude each training row's own cluster.
  Grouped validation gave 79.5% pool classification accuracy with neighbour votes and 73% without.
* The pool classifier also sees 63 [element descriptors](../src/ires_screen/features/motif.py):
  length-window flags, AUG position and Kozak context, longest pyrimidine/C/A runs, the best
  20-nt pyrimidine window, ITAF-type motif densities and composition of the first and last 100 nt.
* [Kernel ridge regression](../src/ires_screen/models/kernel.py) estimates sequence similarity.
* The [second level](../src/ires_screen/models/stack.py) combines basic features and first-level
  predictions using a separate `HistGradientBoostingRegressor` per cell type.
* The [actives-only head](../src/ires_screen/models/active.py) is kernel ridge trained on rows with
  log2 activity above zero. One regressor over all rows is dominated by the spread of inactive
  sequences and says little about the order within actives (S2, S3). The
  [blend](../src/ires_screen/fusion.py) weight comes from a small grid and is chosen on
  out-of-fold predictions of the training partition. It must beat weight zero by 0.1 points.
* [Calibration](../src/ires_screen/calibration.py) preserves S1, S2 and S4 ranks within a
  single fold. Separate calibration maps can change pooled ranks across folds. In the ensemble the stack's
  raw score (before this step) enters the blend, which has its own calibration.

### Validation

The current `nested_cluster_v2` protocol assigns each cluster to one of five folds. Each
outer training partition repeats the complete fit. Inner predictions for calibration use
only that partition. This makes evaluation more expensive than ordinary training.

The primary score uses fixed thresholds on pooled held-out predictions. Fold scores and
their sample standard deviation are diagnostics.

### Common model comparison

The primary result is the sum of S1–S4 out of 75 on all held-out predictions (`pooled_oof`).
Each of 1,686 rows is predicted once while its entire cluster is held out. The 88 missing
hepatocyte measurements only affect terms requiring those measurements. All new reports
use the same fixed S3 thresholds in the [split summary](../reports/evaluation_split.json).

`StratifiedGroupKFold` balances activity patterns and Picornaviridae membership.
All three outputs share row assignments. The outer seed stays at 42 independently of the
model's `--seed`. The five held-out sets contain 337, 337, 338, 337 and 337 rows.
Final fitting can use all 1,686 records. The organizer test set remains separate.

Compare `protocol`, `n_splits` (5), `split_sha256`, dataset version, `thresholds` and
`aggregation` with the split summary. `input_sha256` covers the raw file including line
endings. `split_sha256` identifies the `guid,fold` pairs. The first command below exports
these pairs to a new local file. The second checks an external held-out predictions CSV
with the header `guid,fold,log2_mtubes,log2_tcell,log2_hepa`. Folds start at 1.
Use log₂ predictions here. Submission CSVs use ratios.

```shell
python scripts/check_cv.py --export-folds reports/local/folds.csv
python scripts/check_cv.py --oof reports/local/oof.csv
```

The checker rejects missing, duplicate and misassigned rows. The external evaluator must
separately establish that fitting and calibration excluded held-out labels. Never relabel
old predictions from a different split.

### Descriptors and augmentation

The model uses sequence descriptors (basic, k-mer and 63 element descriptors computed from the
sequence itself, plus 89 composition, motif and ViennaRNA structure features in the tree heads) and
estimated background offsets, with a separate regressor for each cell type.
The RNA-seq matrices (GEO GSE81965 myotubes, GSE146023 hepatocytes, GSE245739 CD8+ T cells) do
not enter the model. With three cell types a cell descriptor takes only three distinct values,
and the separate regressors already capture cell-specific effects. Training uses the organizer
table without augmentation. IRESite, Rfam and the Warm-up records do not enter the model,
because they have no measurements relative to PV in these three cell types.

## Current results

The submitted ensemble under the `nested_cluster_v2` protocol (seed 42): every outer training part refits both
members and the blend calibration. Official S3 thresholds, pooled held-out predictions.
Report: [reports/cv_ensemble.json](../reports/cv_ensemble.json).

| Model | Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
|---|---:|---:|---:|---:|---:|
| Kernel/pool stack | 36.37 | 13.85 | 6.59 | 0.00 | 15.93 |
| Tree heads | 35.28 | 13.83 | 6.45 | 0.00 | 15.00 |
| **Ensemble** | **37.55** | 14.23 | 7.16 | 0.00 | 16.15 |

The figures come from a Linux run (Python 3.13.18, pinned libraries). The kernel/pool stack alone scores 36.29 on
macOS (fold mean 37.58, SD 1.82) against 36.37 on Linux (37.70, 1.95); platform arithmetic moves a total by about 0.1.
Fold mean 39.04 (SD 1.45). Picornaviridae only: 34.37. With one calibrator over all pooled predictions the
ensemble scores 38.21 (diagnostic). Reproduce with `make cv` (about 18 minutes on 32 vCPUs); see
[ensemble.md](ensemble.md) for the interpretation.

### Kernel/pool stack: element descriptors and actives-only head

The kernel/pool stack alone (`make cv MODEL=base`; the table below is a macOS run), with the previous version (no element descriptors and
no actives-only head) as the base.

| Seed | Version | Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 | Fold mean (SD) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | base | 35.74 | 13.86 | 5.99 | 0.00 | 15.90 | 37.05 (1.61) |
| 42 | element descriptors only | 36.16 | 13.85 | 6.29 | 0.00 | 16.02 | 37.60 (1.91) |
| 42 | actives-only head only | 36.18 | 13.79 | 6.52 | 0.00 | 15.88 | 37.34 (1.45) |
| 42 | **both (current)** | **36.29** | 13.79 | 6.56 | 0.00 | 15.94 | 37.58 (1.82) |
| 7 | base | 35.73 | 13.82 | 6.51 | 0.00 | 15.39 | 37.30 (1.34) |
| 7 | both (current) | 36.61 | 13.83 | 7.31 | 0.00 | 15.47 | 37.83 (1.37) |

The two changes add about 0.5 to 0.9 points, almost all of it in S2. Picornaviridae only: 32.52.
The fold spread is about 1.5, so a gain of one point is within noise. Specialised level-2 heads
for classification (S1) and extra kernel scales (k = 4, 5, 7, 8) did not help in separate tests.
The blend weight chosen inside each outer training partition ranged from 0 to 0.1.
Reproduce with `make cv MODEL=base`; the run takes about 7 minutes on 8 cores.

## Earlier results before nested calibration

**36.33/75** in local cross-validation with the official thresholds. The hidden benchmark score is unknown.
The [CV report](../reports/cv_metrics.json) identifies this result as `all_calibrated_leaflet_rhi`.

| Primary CV | Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
|---|---:|---:|---:|---:|---:|
| Calibrated, all rows | **36.33** | 13.85 | 6.17 | 0.00 | 16.31 |

The calibrator used the same pooled out-of-fold predictions and labels for fitting and scoring.
This can make the estimated S3 benefit optimistic. With the official thresholds S3 is zero
both before and after calibration.

The saved run has no recorded start time, Git commit or input checksum.

### Experimental comparisons

These totals use an S3 reference computed separately on each evaluation set.

| Model / subset | Total | S3 / 15 |
|---|---:|---:|
| Raw, all rows | 36.33 | 0.00 |
| Calibrated, all rows | 37.19 | 0.86 |
| Calibrated, Picornaviridae only | 33.00 | 0.71 |

Early prototypes scored 0 for a constant prediction, about 22 for k-mer ridge, 23.5 for
spectrum-kernel ridge and 33.7 for boosting on length, GC fraction and ATG count.
These are historical estimates. The repository does not include the prototype scripts.

### Local validation run

After [setup](../README.md), run this from the repository root.
A separate output path preserves the original report.

```shell
python -m ires_screen -v evaluate --model-type ensemble     # reports/local/cv_ensemble.json
python -m ires_screen -v evaluate --model-type base         # reports/local/cv_base.json
```

## Limitations and failure modes

1. Assay background varies with length and pool. In myotubes the span is about 4.4 log₂ units.
   A different mix of pools or lengths could reduce accuracy.
2. Spearman correlations among active rows are 0.23 in myotubes, 0.44 in T cells and 0.52
   in hepatocytes. Ranking within this group remains difficult.
3. Almost all active myotube and T-cell records belong to Picornaviridae.
   Performance on other families remains uncertain.
4. Calibration narrows the prediction range. The S3 results give little confidence in the
   numerical accuracy of an individual ratio.
5. A weak PV reference could inflate hepatocyte ratios. This is a [hypothesis](eda_findings.md).
6. The code skips windows with ambiguous bases. Lengths outside 300–1,000 nt are beyond
   the training range.
7. With 1,686 records in 1,522 clusters, a difference of one or two points could reflect noise.

## Data, licence and citations

* Training data: organizer-provided MPRA table from YP Biotech (not redistributed here).
* Extension RNA-seq: NCBI GEO series **GSE81965** (myotubes), **GSE146023** (hepatocytes) and
  **GSE245739** (CD8+ T cells) via the organizers' count matrices.
* Code: MIT (see [LICENSE](../LICENSE)); the data are not covered by it.
