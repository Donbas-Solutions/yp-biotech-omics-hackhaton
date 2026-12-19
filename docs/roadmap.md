# Roadmap

Deadlines: **Sun 2026-12-20 11:00 repo freeze** (last commit timestamp counts), then about 45 minutes
to run the pipeline on the benchmark; **submission due 11:45**. Heavy compute runs on Google Colab
(GPU for language-model embeddings); everything else runs locally in about a minute.

## Done

* [x] Scoring replica of the leaflet (S1-S4), verified on training data (kappa, activity definition).
* [x] Cluster-grouped, activity-stratified CV that mirrors the benchmark split.
* [x] Two-level model: spectrum-kernel ridge + pool model -> gradient boosting per cell type.
* [x] Common-slope calibration (keeps S1/S2/S4, improves S3).
* [x] CLI, `predict.py`, tests (synthetic + real-data checks), CI, pinned `environment.yml`.
* [x] EDA: pool artifact, hepatocyte regime, RNA-seq narrative (`docs/eda_findings.md`).

## Next (in order of expected score gain per hour)

1. **Pool classifier 73 % -> 85-90 %** (S4 +, S1 +; oracle ceiling is about +4.5 points).
   Ideas: exact-length one-hot and length-boundary features, 5'/3' end motifs (adapters?),
   family sub-library signal, a classifier per length window.
2. **IRES-signal model for Picornaviridae** (S1 mtubes, S2, S3 are limited here).
   * alignment features: identity to the nearest training actives / to PV IRES (MSA of homologs);
   * secondary structure (ViennaRNA: MFE, ensemble diversity, domain-level features);
   * RNA language-model embeddings (RiNALMo / RNA-FM / Nucleotide Transformer) on Colab, fed into
     the same stacker as one more level-1 expert.
3. **Cell-type descriptors** from the RNA-seq extension (ITAF expression: PTBP1, PCBP2, CSDE1,
   HNRNPA1, SRSF3, ...) to share strength between cell types. Only worth it if CV improves; the
   presentation needs the logic and sources either way.
4. **Augmentation (optional).** Public viral homologs for the MSA / structure models; document every
   source and how it enters training (organizers ask for this explicitly).
5. **Bonus: single-cell-type specialist** once the organizers announce the cell type.
6. **Packaging for the freeze:** re-run `make test cv`, check `python predict.py` on a template-shaped
   input from a clean clone, update README numbers, tag the commit.

## Presentation (5 min, 15 points)

Architecture -> validation design (cluster-grouped CV, why) -> descriptors strategy -> augmentation
strategy -> **limitations and failure modes** (lead with the pool artifact; show `pools.png`; report
Picornaviridae-only metrics; say that the predictions are rank/difference-calibrated, not absolute).
