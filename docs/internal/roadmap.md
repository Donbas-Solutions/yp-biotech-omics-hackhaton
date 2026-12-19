# Internal team plan

[Українська версія](roadmap.uk.md)

Deadlines: **Sun 2026-12-20 11:00 repo freeze** (last commit timestamp counts), then about 45 minutes
to run the pipeline on the benchmark; **submission due 11:45**. Heavy compute (the nested cross-validation of the ensemble)
runs on a rented cloud machine; everything else runs on a laptop.

## Done

* [x] Scoring replica of the leaflet (S1-S4), verified on training data (kappa, activity definition).
* [x] Cluster-grouped, activity-stratified CV that mirrors the benchmark split.
* [x] Two-level model: spectrum-kernel ridge + pool model -> gradient boosting per cell type.
* [x] Common-slope calibration (S3 improved only under local thresholds).
* [x] CLI, `predict.py`, tests (synthetic + real-data checks), CI, pinned `environment.yml`
      (also validated from scratch with micromamba: same tests, bit-identical CV).
* [x] EDA: pool artifact, hepatocyte regime, RNA-seq narrative (`docs/eda_findings.md`).
* [x] Pool classifier upgrade: neighbour votes + L2 regularisation + collapse guard
      (pool top-1 73 % -> 79.5 %; CV 36.1 -> 37.2 after calibration with local S3 thresholds).
* [x] Element descriptors and the actives-only head (nested CV 35.74 -> 36.29).
* [x] Tree heads on composition, motif and ViennaRNA structure features, blended 50/50 with the
      kernel/pool stack: nested CV **37.55** (`reports/cv_ensemble.json`).
* [x] One package (`ires_screen`, tree heads in `ires_screen.trees`), one CLI with the ensemble as the
      default model, every hyper-parameter in `configs/default.yaml`.
* [x] Hepatocyte bonus: specialist compared with the main column (main column recommended).

## Next (in order of expected score gain per hour)

1. **Pool classifier, remaining headroom about 3 points** (true pool means would give about +4.5 in
   the prototype; the upgrade above recovered about one point).
   Tested without gain: other k-mer sizes and vote powers, a length-aware kernel, sequence-end
   motifs. Still open: ask the organizers what defines a pool (a rule would beat any classifier),
   pass a pool-confidence feature (entropy / max probability) to the stacker, hierarchical
   "sub-library -> length window" classification.
2. **IRES-signal model for Picornaviridae** (S1 mtubes, S2, S3 are limited here).
   * alignment features: identity to the nearest training actives / to PV IRES (MSA of homologs);
   * secondary structure: ViennaRNA features are in the tree heads; domain-level features are open;
   * RNA language-model embeddings (RiNALMo / RNA-FM / Nucleotide Transformer) on Colab, fed into
     the same stacker as one more level-1 expert.
3. **Cell-type descriptors** from the RNA-seq extension (ITAF expression: PTBP1, PCBP2, CSDE1,
   HNRNPA1, SRSF3, ...) to share strength between cell types. Implemented as an optional tree head
   (`use_shared`), switched off in the ensemble; the presentation needs the logic and sources either way.
4. **Augmentation (optional).** Public viral homologs for the MSA / structure models; document every
   source and how it enters training (organizers ask for this explicitly).
5. **Bonus:** done; submit the main model's hepatocyte column ([bonus guide](../bonus.md)).
6. **Packaging for the freeze:** re-run `make test cv`, check `python predict.py` on a template-shaped
   input from a clean clone, copy the trained `models/ires_ensemble.joblib` next to the repository (the
   first `predict.py` run otherwise trains it, about 10 minutes on a laptop), tag the commit.

## Questions for the organizers (mentor session)

1. What defines the discrete background levels (library pools, plates, sequencing batches)? Is the
   benchmark drawn from the same pools, and is length a legitimate feature at inference time?
2. Benchmark size: the leaflet says N = 430, the template has 271 empty rows, the briefing said
   about 500. Which is right?
3. Are the R_hi constants in the leaflet computed on benchmark actives only (they are smaller than
   the training spread, so the choice of thresholds affects S3)?
4. May we use public viral sequences (other isolates / homologs) as augmentation, and in which form
   should the sources be cited?
