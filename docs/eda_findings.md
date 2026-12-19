# EDA findings

[Українська версія](eda_findings.uk.md)

Numbers come from the organizer training table (1,686 sequences) unless stated otherwise.
Figures: `reports/figures/` (regenerate with `python scripts/eda_figures.py`).

## 1. The table at a glance

* 1,686 sequences, 300-1000 nt, in 1,522 identity clusters; 88 rows have no hepatocyte value.
* Active = log2 > 0. Prevalence: **12.3 %** (myotubes), **17.8 %** (T cells), **56 %** (hepatocytes).
* **Picornaviridae** (706 sequences) carry 98.6 % / 99.0 % / 28.4 % of the actives in
  myotubes / T cells / hepatocytes. Every other family has about 0 % actives in myotubes and T cells.
  In practice the task in mtubes/tcell is "find the Picornaviridae-like IRES"; hepatocytes are different.
* The benchmark is split by cluster, so all validation here is cluster-grouped.

## 2. Finding: the "inactive" background is a staircase of assay pools

Among sequences that are inactive in both myotubes and T cells, log2 activity is **not** noise around
one floor. It sits on about **18 discrete levels** (DBSCAN on (mtubes, tcell), eps 0.12;
`reports/figures/pools.png`):

* within-level SD (median): 0.073 (mtubes), 0.054 (tcell), 0.25 (hepa);
* pool means explain R² = 0.987 / 0.998 / 0.68 of the variance of those rows;
* the levels span about 4.4 log2 units in myotubes, i.e. **more than the whole signal of actives**;
* all three cell types share the same pool assignment;
* the pool is determined mostly by **sequence length**, with sharp boundaries (e.g. 371 vs 372 nt),
  plus a sub-library effect (Flaviviridae and Picornaviridae have their own pools).

This looks like a batch / library-pool effect of the MPRA (different pools were probably quantified
or normalised separately), **not biology**. We therefore treat it as an artifact to be modelled
explicitly and disclosed.

Why it matters for the score:

* S4 (Spearman of cell-type differences over *all* sequences) is dominated by both-inactive pairs:
  about 90 % of the variance of the mtubes-tcell difference comes from them. Getting the pool right
  is the main lever for S4 and a large part of S1.
* A pool classifier on length + GC + ATG count + 1-3-mer frequencies reaches 73 % top-1 and 86 %
  top-2 accuracy (cluster-grouped CV on pool members). **Without length it reaches only 31.5 %.**
* Length alone is not enough (51 % top-1): some pools are narrow length windows, others are
  *sub-libraries spread over all lengths* (300-1000 nt) or family-specific (Picornaviridae /
  Flaviviridae pools). Adding **neighbour votes** (pool labels of the most similar training
  sequences: 6-mer cosine similarity to the power 10, own cluster excluded) lifts top-1 to
  **79.5 %**, and the Spearman correlation between predicted and true mtubes-tcell difference on
  pool members from 0.60 to 0.71. Sequence ends (prefix / suffix k-mers) do not identify pools (no
  adapters), and other k, other powers and a length-aware kernel did not help further.
* **Robustness finding.** Multiclass gradient boosting without L2 regularisation collapsed (one class
  predicted for everything, training accuracy 0.22) in 1 of 15 CV folds with the original features
  and in 3 of 15 with sharper neighbour votes. `PoolConfig.l2_regularization = 1.0` removes it (0 of
  15), and `PoolModel` retries with stronger regularisation and warns if a fit ever looks collapsed.
* Prototype oracle: giving the two-level model the *true* pool means raises the cross-validated score
  from about 35.8 to 40.3 (S4 15.8 -> 19.3). That is the ceiling of "better pool classification";
  the upgraded classifier recovered about one point of it in the repo CV (36.1 -> 37.2 after calibration with local S3 thresholds).

Honest reading: a good part of the score is not IRES biology. Reports therefore include a
Picornaviridae-only block (`all_*` vs `picornaviridae_calibrated` in `reports/cv_metrics.json`).
That block removes the between-family artifact, not the within-family pool structure.

## 3. Finding: hepatocytes are a separate regime

* log2 hepa is roughly unimodal around 0 (median +0.15); 56 % of rows are "active".
* Spearman with the other cell types is negative: -0.36 (vs mtubes), -0.38 (vs tcell), whereas
  mtubes-tcell is +0.744.
* Hypothesis (consistent with the data, **not tested**): ratios in hepatocytes are inflated because
  the PV IRES reference is weak there. The extension RNA-seq (GSE81965 / GSE146023 / GSE245739)
  shows that two known PV-IRES trans-acting factors are low in hepatocytes:

  | gene | hepatocytes | myotubes | CD8+ T cells |
  |---|---|---|---|
  | CSDE1 (UNR), log2 CPM | 1.25 | 9.67 | 7.68 |
  | HNRNPA1, log2 CPM | 4.18 | 8.82 | 10.09 |

  Marker genes (ALB, CD8A, MYOG, ...) confirm the identity of the three profiles.

## 4. What this means for modelling

| observation | consequence |
|---|---|
| background levels depend on length/pool | explicit pool module; length is kept as a feature and **disclosed** |
| S1, S2 invariant to monotone per-cell transforms; S4 invariant to a *common* positive slope | calibrate with one shared slope and per-cell intercepts (`calibration.py`) |
| S3 (RMSE on true actives) is hurt by over-spread predictions | shrink with the common slope (grid-searched; 0.20 in the final CV); worth about +0.9 points |
| within-active ranking is hard (Spearman about 0.15 / 0.37 / 0.51 in CV) | S2 and S3 stay low; this is where an IRES-signal model must add value |
| mtubes AUPRC 0.52 vs prevalence 0.12 | detecting actives in myotubes is the weakest block |

## 5. Questions for the organizers (mentor session)

1. What defines the discrete background levels (library pools, plates, sequencing batches)? Is the
   benchmark drawn from the same pools, and is length a legitimate feature at inference time?
2. Benchmark size: the leaflet says N = 430, the template has 270 empty rows, the briefing said
   about 500. Which is right?
3. Are the R_hi constants in the leaflet computed on benchmark actives only (they are smaller than
   the training spread, which makes S3 harder than in our CV)?
4. May we use public viral sequences (other isolates / homologs) as augmentation, and in which form
   should the sources be cited?
