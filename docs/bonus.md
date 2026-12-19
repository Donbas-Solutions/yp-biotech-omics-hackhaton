# Hepatocyte bonus

[Українська](bonus.uk.md) · [Documentation index](README.md) · [Ensemble](ensemble.md)

The [organizer update](https://github.com/YP-Biotech/KSEWinOmicsHackathon2026/blob/041fd8cec947db616d7c0b28d47bf0e1368145c5/BonusTaskDescription.md)
allows a separate hepatocyte model or the hepatocyte column of the main submission.
Keep the main submission intact in either case.

Recommendation for this run: use the main submission's hepatocyte column for the bonus.
Both main predictors outscored the specialist in all four held-out folds.
The [full comparison](../reports/bonus_cv.json) includes results for each fold.

| Model | Average precision | Active Spearman | Active log2 RMSE | Pooled points / 9 |
|---|---:|---:|---:|---:|
| [Main ensemble](ensemble.md) | 0.895 | 0.509 | 0.3926 | 3.81 |
| Default main model | 0.897 | 0.517 | 0.4024 | 3.85 |
| Hepatocyte specialist | 0.885 | 0.484 | 0.3912 | 3.67 |

These are local estimates. The main ensemble gained 0.07 points over the specialist
on detection and 0.08 on ranking. It scores 0.04 below the default main model here, and 0.06 below the earlier
two-member ensemble (3.88) that had no LightGBM heads. These hepatocyte-only differences are within noise.
All three pooled RMSEs exceeded the leaflet ceiling,
so the magnitude block contributed zero points. Scoring pooled predictions can differ
from averaging the four scores because each block is clipped separately.
The numbers come from a run on Linux with Python 3.13 at commit `69d6003`, which took about eight minutes
on 32 cores. The report stores the configuration, package versions and a hash of the input table.

## Reproduce the specialist

Use the [pinned environment](../environment.yml) and set `IRES_TRAIN_PATH` as in the
[data guide](../data/README.md). Run from the repository root.
Use Python 3.13 with the pinned package versions, and train the model in the same environment
that runs inference: a saved model is not portable across Python or scikit-learn versions.

```shell
python -m ires_screen.bonus train
python -m ires_screen.bonus predict --input benchmark.csv --output bonus_Donbas_Solutions.csv
```

Training also accepts `--train PATH`. Both commands accept `--model PATH` and default to
`models/bonus_hepa.joblib`. Only load trusted local models and caches. ViennaRNA features
are cached by sequence list in `models/feature_cache`. The first run can take several minutes.

The specialist reads only `guid`, `sequence`, `cluster` and `rel_hepa`. The organizer table
has 1,598 measured rows in 1,454 clusters after excluding 88 missing labels. It derives
the log2 target and the active flag (ratio above one) from that single measurement.
It computes sequence features and fits the tree regressors from [the ensemble](ensemble.md)
with one target, seed 42 and no shared model. The tree-head hyper-parameters are the `trees:` section of
[configs/default.yaml](../configs/default.yaml). Four inner folds group by cluster and
balance hepatocyte activity alone. Their held-out scores determine scaling and calibration.

## Choose the CSV layout

Use a populated benchmark with `guid,sequence`, optionally followed by `rel_hepa` or
the three main prediction columns. The empty organizer template contains no sequences.
The default bonus export contains `guid,sequence,rel_hepa` and preserves the benchmark order.
The bonus description does not specify a separate header. If the organizers require the full
five-column layout, supply a matching main submission to retain its other two columns.

```shell
python -m ires_screen.bonus predict --input benchmark.csv --main-submission submission_Donbas_Solutions.csv --output bonus_full_Donbas_Solutions.csv
python scripts/check_submission.py bonus_full_Donbas_Solutions.csv --reference benchmark.csv
```

The second command uses the main checker and expects the two- or five-column benchmark.
Both export paths check for unique IDs and finite positive ratios before replacing the output.

## Compare with the fallback

```shell
python scripts/evaluate_bonus.py --jobs 4 --output reports/local/bonus.json
```

This comparison requires the full organizer TSV for the two main models. Only sequence
features are cached across folds. Each of four outer folds holds out whole clusters
and refits every model, including calibration. The default predictor and the ensemble
may use the other cell types on training clusters. The specialist never receives those
measurements. Every model is evaluated on the same 1,598 held-out rows across folds.

The local estimate uses the main leaflet formulas with each block scaled to three points.
It scores average precision on all measured rows, then Spearman correlation and log2 RMSE
on the 895 true actives. The fixed hepatocyte RMSE ceiling is 0.3858. Distribution shifts
and prior model selection on this table can affect how well local scores transfer.
