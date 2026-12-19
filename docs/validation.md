# Validation

[Українська](validation.uk.md) · [Documentation index](README.md) · [Ensemble](ensemble.md) · [Method](method.md)

This page defines how the model is scored locally, lists the results and states what they do and do not show.
The committed report is [`reports/cv_ensemble.json`](../reports/cv_ensemble.json).

## Scoring

The scorer is [`scoring.py`](../src/ires_screen/scoring.py), a replica of the formulas in the organizers' leaflet.
A sequence is active in a cell type when its log2 ratio to the PV IRES is above zero.

| Block | Points | Definition                                                                                                          |
| ----- | -----: | ------------------------------------------------------------------------------------------------------------------- |
| S1    |     21 | 7 points per cell type: `(AUPRC - p) / (1 - p)` clipped to [0, 1], where `p` is the share of actives                |
| S2    |     18 | 6 points per cell type: Spearman correlation of prediction and measurement among the actives, clipped to [0, 1]     |
| S3    |     15 | 5 points per cell type: `(R_hi - RMSE) / (R_hi - R_lo)` clipped to [0, 1], RMSE of log2 among the actives           |
| S4    |     21 | 21 times the mean over the three cell-type pairs of the Spearman correlation between predicted and measured log2 differences, clipped to [0, 1] |

The constants are R_lo = 0.1247 and R_hi = 0.4911 (myotubes), 0.6976 (T cells), 0.3858 (hepatocytes). Hepatocyte
rows without a measurement are left out of the terms that need them.

## Protocol

The protocol is called `nested_cluster_v2`.

1. The outer split assigns each identity cluster to one of five folds with `StratifiedGroupKFold` (seed 42),
   stratified by activity pattern and Picornaviridae membership. All three cell types share the assignment.
   The held-out sets contain 337, 337, 338, 337 and 337 rows. The seed of the split stays at 42 whatever seed a model
   uses.
2. For each fold the model is fitted on the other four, including every inner step: the out-of-fold level-1
   predictions, the pool discovery, the blend weights and the calibration. Held-out labels never enter a fit.
3. The five sets of held-out predictions are pooled, so each of the 1,686 rows is predicted once while its whole
   cluster is held out, and scored once with the fixed thresholds above. This pooled score is the primary result.
4. Fold scores and their standard deviation are diagnostics.

`reports/evaluation_split.json` and every report store the protocol name, the number of folds, the SHA-256 of the
`guid,fold` pairs, the thresholds and the aggregation. Reports are comparable only when these match.

An external model can be checked against the same split:

```shell
python scripts/check_cv.py --export-folds reports/local/folds.csv
python scripts/check_cv.py --oof reports/local/oof.csv
```

The checker rejects missing, duplicate and misassigned rows. It cannot show that the external model excluded the
held-out labels from its fitting and calibration, so that has to be established separately.

## Results

### Models

| Model                                   |     Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 |
| --------------------------------------- | --------: | ------: | ------: | ------: | ------: |
| Kernel/pool stack                       |     36.37 |   13.85 |    6.59 |    0.00 |   15.93 |
| Tree heads                              |     35.28 |   13.83 |    6.45 |    0.00 |   15.00 |
| LightGBM heads, uncalibrated            |     35.90 |   13.61 |    6.23 |    0.00 |   16.05 |
| Kernel/pool stack and tree heads        |     37.55 |   14.23 |    7.16 |    0.00 |   16.15 |
| **Ensemble, calibrated in each fold**   | **38.05** |   14.27 |    7.21 |    0.00 |   16.57 |
| Ensemble without calibration            |     38.34 |   14.28 |    7.22 |    0.00 |   16.84 |
| Ensemble, one calibrator over all folds |     38.39 |   14.28 |    7.22 |    0.05 |   16.84 |
| Ensemble on Picornaviridae rows only    |     34.64 |   11.91 |    7.15 |    0.00 |   15.58 |

The ensemble blends the three models above it. The row "Kernel/pool stack and tree heads" is the ensemble before
the LightGBM heads were added, scored in the same run. The last three rows are diagnostics. The single calibrator
sees all pooled predictions and the labels it is then scored on, which makes its S3 optimistic. The
Picornaviridae row removes the contrast between families and keeps the structure within the family.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Left: points per scoring block for the kernel/pool stack, the tree heads, the LightGBM heads and the ensemble. Right: precision-recall curves of the ensemble in the three cell types, with the share of actives as dashed lines." width="100%">
</picture>

### Per cell type

| Cell type    | Rows | Actives | Share of actives | AUPRC | Spearman among actives | RMSE among actives | S3 threshold |
| ------------ | ---: | ------: | ---------------: | ----: | ---------------------: | -----------------: | -----------: |
| Myotubes     | 1,686 |     207 |            0.123 | 0.560 |                  0.240 |              0.673 |       0.4911 |
| T cells      | 1,686 |     300 |            0.178 | 0.804 |                  0.440 |              0.701 |       0.6976 |
| Hepatocytes  | 1,598 |     895 |            0.560 | 0.903 |                  0.523 |              0.387 |       0.3858 |

AUPRC is well above the share of actives in every cell type. Ordering the actives is weaker, most of all in
myotubes.

### Cell-type differences

S4 correlates the predicted and measured log2 differences between two cell types over all sequences. The three
correlations are 0.63 (myotubes minus T cells), 0.85 (myotubes minus hepatocytes) and 0.89 (T cells minus
hepatocytes).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/differences-dark.svg">
  <img src="assets/differences-light.svg" alt="Predicted against measured log2 difference for the three cell-type pairs. Sequences active in both cell types are marked." width="100%">
</picture>

Most of this correlation comes from sequences that are inactive in at least one of the two cell types, where the
difference is set by the assay background levels. Among the sequences active in both cell types the correlation
is 0.32 (myotubes minus T cells, 184 sequences), 0.46 (myotubes minus hepatocytes, 98) and 0.49 (T cells minus
hepatocytes, 107). A high S4 therefore shows that the background is predicted well. It does not show that the
model resolves small cell-type preferences of active elements.

### Magnitude among actives

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/actives-dark.svg">
  <img src="assets/actives-light.svg" alt="Predicted against measured log2 activity for the active sequences in each cell type. The predictions are compressed towards the mean." width="100%">
</picture>

The predictions are compressed towards the mean of the actives. That compression is what the calibration does
on purpose, since it lowers the RMSE of a weakly ordered group. It is still not enough to pass the S3 thresholds
in the pooled setting.

### Folds

| Fold | Rows | Total |    S1 |    S2 |    S3 |    S4 |
| ---: | ---: | ----: | ----: | ----: | ----: | ----: |
|    1 |  337 | 38.92 | 14.50 |  7.74 |  0.00 | 16.69 |
|    2 |  337 | 38.27 | 14.04 |  7.26 |  0.33 | 16.63 |
|    3 |  338 | 39.18 | 14.32 |  6.53 |  1.48 | 16.85 |
|    4 |  337 | 40.98 | 14.86 |  8.55 |  0.31 | 17.26 |
|    5 |  337 | 39.08 | 15.15 |  6.22 |  0.84 | 16.87 |

The mean of the fold totals is 39.28 with a standard deviation of 1.01. It is higher than the pooled 38.05:
the pool mixes predictions of five separately fitted models and calibration maps, which lowers the pooled ranks.
S3 is above zero in single folds and zero in the pool. Fold results differ by about one point, so differences of
a point or less between models are not distinguishable.

### Kernel/pool stack ablation

The kernel/pool stack alone, macOS run (`make cv MODEL=base`, about 7 minutes on 8 cores). The base is the
version without the element descriptors and without the actives-only head.

| Seed | Version                         |     Total | S1 / 21 | S2 / 18 | S3 / 15 | S4 / 21 | Fold mean (SD) |
| ---: | ------------------------------- | --------: | ------: | ------: | ------: | ------: | -------------: |
|   42 | base                            |     35.74 |   13.86 |    5.99 |    0.00 |   15.90 |    37.05 (1.61) |
|   42 | element descriptors only        |     36.16 |   13.85 |    6.29 |    0.00 |   16.02 |    37.60 (1.91) |
|   42 | actives-only head only          |     36.18 |   13.79 |    6.52 |    0.00 |   15.88 |    37.34 (1.45) |
|   42 | **both (current)**              | **36.29** |   13.79 |    6.56 |    0.00 |   15.94 |    37.58 (1.82) |
|    7 | base                            |     35.73 |   13.82 |    6.51 |    0.00 |   15.39 |    37.30 (1.34) |
|    7 | both (current)                  |     36.61 |   13.83 |    7.31 |    0.00 |   15.47 |    37.83 (1.37) |

The two changes add 0.5 to 0.9 points, almost all of it in S2. Specialised level-2 heads for classification (S1)
and extra kernel scales (k = 4, 5, 7, 8) did not help in separate tests. The weight of the actives-only
head chosen inside the outer training parts ranged from 0 to 0.1. On Linux, the platform of the results above,
the same stack scores 36.37.

### Earlier estimate

Before the nested calibration, the local estimate was 36.33 of 75 (`reports/cv_metrics.json`,
`all_calibrated_leaflet_rhi`). The calibrator in that run was fitted and scored on the same pooled out-of-fold
predictions, which can make the S3 gain optimistic. The saved run has no recorded start time, Git commit or input
checksum, so the nested results above replace it.

## Reproduction

After [setup](development.md#environment), set `IRES_TRAIN_PATH` and run from the repository root:

```shell
python -m ires_screen -v evaluate --model-type ensemble --save-oof reports/local/oof_ensemble.csv
python -m ires_screen -v evaluate --model-type base
```

The ensemble run takes about 18 minutes on 32 vCPUs and 3.5 minutes per fold. The reports are written to
`reports/local/` so that the committed report stays unchanged. Totals agree with the committed report within about
0.1 across platforms.

`scripts/figures.py` redraws the figures of this page from the held-out predictions. Before drawing, it rescores
the predictions and stops if any total, per-cell score or pairwise correlation differs from the committed report:

```shell
python scripts/figures.py results differences actives --oof reports/local/oof_ensemble.csv
```

## Limitations

1. Assay background varies with length and pool. In myotubes the levels span about 4.4 log2 units. A different
   mix of pools or lengths in the benchmark could reduce the accuracy.
2. Spearman correlations among active rows are 0.23 in myotubes, 0.44 in T cells and 0.52 in hepatocytes.
   Ranking within the actives remains difficult.
3. Almost all active myotube and T-cell sequences are Picornaviridae, so performance on other families is
   uncertain. A hold-out of whole families was run only for the tree heads (25.0 of 75).
4. Calibration narrows the prediction range. The S3 results give little confidence in the numerical accuracy of an
   individual ratio.
5. The weak PV reference in hepatocytes could inflate hepatocyte ratios. This is a [hypothesis](eda_findings.md#hepatocytes-are-a-separate-regime)
   that has not been tested.
6. Windows with ambiguous bases are skipped. Lengths outside 300 to 1,000 nt are outside the training range.
7. With 1,686 records in 1,522 clusters, a difference of one or two points between models could be noise, and the
   design choices were made on the same table.
8. The hidden benchmark score is unknown.
