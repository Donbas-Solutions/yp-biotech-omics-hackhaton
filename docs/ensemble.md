# Ensemble: kernel/pool stack + tree heads

`python -m ires_screen.ensemble train` / `predict --input benchmark.csv --output submission_Team.csv`
(needs ViennaRNA: `pip install -e ".[structure]"`). Model file: `models/ires_ensemble.joblib` (git-ignored).

## What it is

50/50 blend of the z-scored out-of-fold scores of

1. the existing `ires_screen` pipeline (spectrum-kernel ridge + pool model -> boosting; *raw*, before its own calibration), and
2. `irespred` (vendored in `src/irespred`): random forests / boosting on 89 composition, motif, positional and ViennaRNA
   features, with "full-range" and "clipped at log2 = -1" heads.

The blend is then calibrated with one rule: centre on the training actives and shrink with a common slope chosen for S3
(S1, S2 and S4 depend only on ranks, so this is free).

## Evidence (common split `nested_cluster_v2`, 5 folds, pooled OOF, leaflet R_hi)

| model | total | S1 | S2 | S4 | AUPRC mtubes / tcell / hepa |
|---|---:|---:|---:|---:|---|
| `ires_screen`, raw score (one calibrator, as deployed) | 36.33 | 13.85 | 6.15 | 16.33 | 0.523 / 0.786 / 0.904 |
| `irespred` alone | 35.93 | 13.89 | 6.52 | 15.52 | 0.560 / 0.788 / 0.887 |
| **50/50 blend** | **37.81** | 14.28 | 6.92 | 16.61 | 0.561 / 0.796 / 0.907 |

`ires-screen evaluate` reports 35.70 for `ires_screen` because every outer fold has its own calibration map and the offsets
differ between folds, which lowers the *pooled* ranks. That artefact does not exist when one model is fitted on all data,
so the fair gain of the blend is about **+1.5** (vs 36.33), not +2.1.

* Blend >= best single model in all 5 outer folds (S1+S2+S4: 37.5 / 37.1 / 37.0 / 39.2 / 38.0 vs best single 37.3 / 34.7 / 36.3 / 37.9 / 37.1).
* Cluster bootstrap (150 resamples) of the gain over the better single model: +1.3, 90 % interval [0.6, 1.9].
* Weights 0.25 / 0.5 / 0.75 give 37.6 / 37.8 / 37.3: the optimum is flat, 0.5 is used.
* Why it works: the models are complementary - the pool model gives the assay background (cell-type differences, S4),
  the tree heads give better ranking of the myotube actives (AUPRC, S2).

### What to expect on a benchmark of N = 430

400 random draws of ~430 rows (whole clusters) from the out-of-fold predictions, with R_hi recomputed on each draw
(the leaflet defines R_hi on the benchmark itself): blend **39.2 +- 1.7** (5-95 %: 36.2-41.7) vs 37.4 / 37.2 for the single
models; the blend wins in 97 % / 100 % of draws (mean gain +1.7 / +1.9). Treat these as *optimistic*: design choices of both
models were tuned on these same 1,686 rows, and the draws assume the benchmark resembles the training data at cluster level.
The leaflet's R_hi (0.491 / 0.698 / 0.386) is lower than in random draws (0.652 / 0.760 / 0.434), i.e. the benchmark's actives sit
tighter around kappa; dropping the top ~1-9 % of actives to match it changes S2 and S3 by < 0.1 point.
Whole-family hold-out was only run for `irespred` (25.0 / 75) and **not** for the blend.

## Caveats

* Blend weights and the evidence above come from the same 1,686 rows (one weight, flat optimum - low risk, but not independent).
* The ensemble needs ViennaRNA and the vendored package; inference takes ~2 min per 430 sequences (RNA folding).
* The saved `ires_ensemble.joblib` is a pickle tied to the library versions in the environment.
