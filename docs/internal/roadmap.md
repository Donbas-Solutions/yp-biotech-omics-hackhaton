# Team plan

[Українська](roadmap.uk.md) · [Documentation index](../README.md)

Deadlines: repository freeze on Sunday 2026-12-20 at 11:00 (the time of the last commit counts), then about 45
minutes to run the model on the benchmark. The submission is due at 11:45. Heavy computation, such as the nested
cross-validation of the ensemble and the bonus comparison, runs on a rented cloud machine. Everything else runs
on a laptop.

## Done

* [x] Replica of the leaflet scoring (S1 to S4), checked on the training data.
* [x] Cross-validation grouped by cluster and stratified by activity, which mirrors the benchmark split.
* [x] Two-level model: spectrum-kernel ridge and pool model, then gradient boosting per cell type.
* [x] Calibration with a common slope. It improved S3 only under local thresholds.
* [x] CLI, `predict.py`, tests, CI and a pinned `environment.yml`. The environment was also built from scratch
      with micromamba: same tests, identical cross-validation.
* [x] Data analysis: the pool artefact, the hepatocyte regime, the RNA-seq narrative.
* [x] Pool classifier upgrade with neighbour votes, L2 regularisation and a collapse guard. Top-1 pool accuracy
      rose from 73 % to 79.5 %.
* [x] Element descriptors and the actives-only head: nested cross-validation 35.74 to 36.29.
* [x] Tree heads on composition, motif and ViennaRNA structure features, blended 50/50 with the kernel/pool
      stack: nested cross-validation 37.55 (`reports/cv_ensemble.json`).
* [x] LightGBM heads on k-mer, motif and windowed folding features, blended with the first two models: nested
      cross-validation 38.05. The gain of 0.50 comes almost entirely from S4; the feature variant was chosen
      after seeing results.
* [x] One package (`ires_screen`, tree heads in `ires_screen.trees`, LightGBM heads in `ires_screen.lgbm`),
      one CLI with the ensemble as the default model, every hyper-parameter in `configs/default.yaml`.
* [x] Hepatocyte bonus: the specialist was compared with the main column, and the main column is recommended.
* [x] Documentation set with Ukrainian twins and figures that are checked against the report.

## Before the freeze

1. Push the last commit and check that CI on `main` is green.
2. Copy `models/ires_ensemble.joblib` to the machine that runs the benchmark. Without it, the first
   `predict.py` run trains the model, which takes about eleven minutes on a laptop.
3. On the benchmark: `scripts/check_submission.py --input-only`, then `predict.py`, then
   `scripts/check_submission.py --reference`. See [usage](../usage.md).
4. Submit `submission_Donbas_Solutions.csv` through the organizers' channel. The file is never committed. Its
   `rel_hepa` column serves the [bonus](../bonus.md).
5. Ask the organizers for the format of the five-minute presentation. The deck is kept outside the repository.

## Ideas, by expected score gain per hour

1. **Pool classifier.** About 3 points of headroom: giving the model the true pool means gave about +4.5 in a
   prototype, and the upgrade above recovered about one point. Tested without gain: other k-mer sizes and vote
   powers, a length-aware kernel, motifs at the sequence ends. Still open: ask the organizers what defines a
   pool (a rule would beat any classifier), pass a pool-confidence feature (entropy or maximum probability) to
   the stacker, classify hierarchically from sub-library to length window.
2. **IRES-signal model for Picornaviridae.** S1 in myotubes, S2 and S3 are limited here.
   * Alignment features: identity to the nearest training actives and to the PV IRES, from an alignment of
     homologs.
   * Secondary structure: ViennaRNA features are in the tree heads, domain-level features are open.
   * Embeddings of RNA language models (RiNALMo, RNA-FM, Nucleotide Transformer) on a GPU machine, fed to the
     stacker as one more level-1 expert.
3. **Cell-type descriptors** from the RNA-seq extension (expression of PTBP1, PCBP2, CSDE1, HNRNPA1, SRSF3 and
   others) to share strength between cell types. This exists as an optional tree head (`use_shared`) that is
   switched off in the ensemble. The presentation needs its logic and sources either way.
4. **Augmentation, optional.** Public viral homologs for alignment and structure models. Every source and the way
   it enters training has to be documented, which the organizers ask for explicitly.

## Questions for the organizers

1. What defines the discrete background levels (library pools, plates, sequencing batches)? Is the benchmark drawn
   from the same pools, and is length a legitimate feature at inference time?
2. How large is the benchmark? The leaflet says N = 430, the template has 271 empty rows and the briefing said
   about 500.
3. Are the R_hi constants of the leaflet computed on the benchmark actives only? They are smaller than the spread
   of the training table, so the choice of thresholds affects S3.
4. May we use public viral sequences (other isolates and homologs) as augmentation, and in which form should the
   sources be cited?
