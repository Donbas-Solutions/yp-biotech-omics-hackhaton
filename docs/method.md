# Method and validation results

[Українська версія](method.uk.md) · [Main solution](../README.md) · [Data analysis](eda_findings.md)

## Method

```
sequence ──┬─ spectrum-kernel ridge (6-mers, cos^3) ──────────┐ level-1 experts, out-of-fold
           ├─ pool model: expected background offsets ────────┤ (inner cluster-grouped CV)
           └─ [length, GC, #ATG] ─────────────────────────────┤
                                                              ▼
                           gradient boosting, one per cell type (level 2)
                                                              ▼
                  common-slope affine calibration (shared slope, per-cell intercept)
                                                              ▼
                              log2 prediction  ->  2**x  ->  ratio
```

* The [pool model](../src/ires_screen/models/pools.py) estimates the assay background.
  The [plot](../reports/figures/pools.png) shows about 18 levels. DBSCAN identifies them on the
  training portion of each split. Neighbour votes exclude each training row's own cluster.
  Grouped validation gave 79.5% pool classification accuracy with neighbour votes and 73% without.
* [Kernel ridge regression](../src/ires_screen/models/kernel.py) estimates sequence similarity.
* The [second level](../src/ires_screen/models/stack.py) combines basic features and first-level
  predictions using a separate `HistGradientBoostingRegressor` per cell type.
* [Calibration](../src/ires_screen/calibration.py) preserves S1, S2 and S4 ranks within a
  single fold. Separate calibration maps can change pooled ranks across folds.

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

The model uses sequence descriptors and estimated background offsets, with a separate regressor
for each cell type. The RNA-seq matrices inform interpretation only. Training uses the organizer
table without augmentation. Additional Warm-up records do not enter the model.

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
python -m ires_screen -v evaluate --report reports/local/cv_metrics.json
```

## Limitations and failure modes

1. Assay background varies with length and pool. In myotubes the span is about 4.4 log₂ units.
   A different mix of pools or lengths could reduce accuracy.
2. Spearman correlations among active rows are 0.15 in myotubes, 0.37 in T cells and 0.51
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
