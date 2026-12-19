# Data analysis

[Українська](eda_findings.uk.md) · [Documentation index](README.md) · [Method](method.md)

This page summarises what the organizer training table shows and how each finding shaped the model. All numbers
come from the table of 1,686 sequences unless stated otherwise. `scripts/figures.py data pools` redraws the
figures.

## The table

* 1,686 sequences of 300 to 1,000 nt in 1,522 identity clusters. 88 rows have no hepatocyte value.
* A sequence is active in a cell type when its log2 ratio to the PV IRES is above zero. The share of actives is
  12.3 % in myotubes, 17.8 % in T cells and 56 % in hepatocytes.
* The 706 Picornaviridae sequences hold 98.6 % of the active myotube rows, 99.0 % of the active T-cell rows and
  28.4 % of the active hepatocyte rows. Every other family has almost no actives in myotubes and T cells. In those two cell
  types the task amounts to finding Picornaviridae-like IRES elements. Hepatocytes behave differently.
* The benchmark is split by cluster, so all validation here is grouped by cluster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/data-dark.svg">
  <img src="assets/data-light.svg" alt="Left: histograms of log2 activity in the three cell types. Right: log2 activity in T cells against myotubes, with Picornaviridae sequences marked." width="100%">
</picture>

The histograms show the structure that the rest of this page is about. Myotubes and T cells have most of their
mass at strongly negative values in narrow peaks. Hepatocytes form one peak around zero. The Spearman correlation
between myotubes and T cells is 0.74.

## The inactive background is a staircase of assay pools

Among sequences that are inactive in both myotubes and T cells, log2 activity is not noise around one floor. It
sits on about 18 discrete levels. DBSCAN on (myotubes, T cells) with `eps` 0.12 finds 18 clusters that hold 1,096
of the 1,686 rows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pools-dark.svg">
  <img src="assets/pools-light.svg" alt="Log2 activity against sequence length in myotubes and T cells. Inactive sequences form horizontal bands, one per background level." width="100%">
</picture>

* The median within-level SD is 0.073 in myotubes, 0.054 in T cells and 0.25 in hepatocytes.
* The pool means explain R² = 0.987, 0.998 and 0.68 of the variance of these rows in the three cell types.
* The levels span about 4.4 log2 units in myotubes, more than the whole signal of the actives.
* All three cell types share the pool assignment.
* The pool depends mostly on sequence length, with sharp boundaries (371 against 372 nt), and on a sub-library
  effect: Flaviviridae and Picornaviridae have pools of their own.

This looks like a batch or library-pool effect of the assay, with pools quantified or normalised separately, and
not like biology. The model treats it as an artefact: it predicts the pool explicitly, keeps length as a feature
and discloses both.

Why it matters for the score:

* S4 correlates cell-type differences over all sequences. About 90 % of the variance of the myotubes minus
  T cells difference comes from sequences inactive in both, so predicting the pool is the main lever for S4 and
  a large part of S1.
* A pool classifier on length, GC fraction, ATG count and 1- to 3-mer frequencies reaches 73 % top-1 and 86 %
  top-2 accuracy in cluster-grouped cross-validation on pool members. Without length it reaches 31.5 %.
* Length alone gives 51 % top-1. Some pools are narrow length windows, others are sub-libraries spread over all
  lengths or specific to a family.
* Neighbour votes (pool labels of the most similar training sequences, 6-mer cosine similarity to the power 10,
  own cluster excluded) lift top-1 to 79.5 % and the Spearman correlation between predicted and true myotubes
  minus T cells difference on pool members from 0.60 to 0.71. Sequence ends do not identify pools. Other values
  of k, other powers and a length-aware kernel did not help further.
* Multiclass gradient boosting without L2 regularisation collapsed to one class (training accuracy 0.22) in 1 of
  15 cross-validation folds with the original features and in 3 of 15 with sharper votes.
  `pools.l2_regularization = 1.0` removes it (0 of 15), and `PoolModel` retries with stronger regularisation and
  warns if a fit still looks collapsed.
* In a prototype, giving the two-level model the true pool means raised the cross-validated score from about 35.8
  to 40.3 (S4 from 15.8 to 19.3). That is the ceiling of better pool classification. The upgraded classifier
  recovered about one point of it.

A good part of the score therefore does not come from IRES biology. The reports include a Picornaviridae-only
block (`picornaviridae_calibrated_leaflet_rhi` in `reports/cv_ensemble.json`). It removes the contrast between
families and keeps the pool structure within the family.

## Hepatocytes are a separate regime

* log2 activity in hepatocytes is roughly unimodal around zero (median +0.15) and 56 % of rows are active.
* Its Spearman correlation with the other cell types is negative, -0.36 against myotubes and -0.38 against T
  cells, while myotubes against T cells is +0.70 on the same 1,598 rows.
* Hypothesis, consistent with the data and not tested: hepatocyte ratios are inflated because the PV IRES
  reference is weak in these cells. The extension RNA-seq (GSE81965, GSE146023, GSE245739) shows that two
  known trans-acting factors of the PV IRES are low in hepatocytes:

  | Gene                  | Hepatocytes | Myotubes | CD8+ T cells |
  | --------------------- | ----------: | -------: | -----------: |
  | CSDE1 (UNR), log2 CPM |        1.25 |     9.67 |         7.68 |
  | HNRNPA1, log2 CPM     |        4.18 |     8.82 |        10.09 |

  Marker genes (ALB, CD8A, MYOG and others) confirm the identity of the three profiles.

## What this means for the model

| Observation                                                                            | Consequence                                                                                             |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Background levels depend on length and pool                                            | An explicit pool model. Length stays a feature and is disclosed                                         |
| S1 and S2 are invariant to monotone per-cell transforms, S4 to a common positive slope | One shared slope and one intercept per cell type in the calibration ([method](method.md#calibration))   |
| S3 scores the RMSE among actives                                                       | Calibration shrinks predictions towards the actives. S3 is still zero with the official thresholds ([validation](validation.md#results)) |
| Spearman correlation among actives is 0.23, 0.44 and 0.52                              | Ranking the actives is the weakest part, most of all in myotubes                                        |
| Myotube AUPRC is 0.55 at a share of actives of 0.12                                    | Myotubes earn the fewest S1 points of the three cell types                                              |
