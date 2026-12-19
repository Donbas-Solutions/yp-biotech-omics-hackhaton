# Configuration

[Українська](configuration.uk.md) · [Documentation index](README.md) · [Usage](usage.md)

All hyper-parameters live in [`configs/default.yaml`](../configs/default.yaml). The typed dataclasses in
[`src/ires_screen/config.py`](../src/ires_screen/config.py) hold the same defaults, and a test fails when the two differ.

## Using a configuration

Without `--config` the commands use the built-in defaults, which equal `default.yaml`. To change a value, copy
the file, edit it and pass it to any command:

```shell
cp configs/default.yaml configs/mine.yaml
python -m ires_screen evaluate --config configs/mine.yaml --report reports/local/mine.json
```

* A key that does not exist is an error, so a typo cannot pass silently.
* Keys that you leave out keep their default.
* A saved model keeps the configuration it was trained with. `predict` ignores `--config` for a saved model
  and logs a warning; add `--retrain` to train with the new file.
* Every metrics report stores the configuration of its run under `config`.

## Top level

| Key    | Default | Meaning                                                                                  |
| ------ | ------: | ---------------------------------------------------------------------------------------- |
| `seed` |      42 | Seeds every estimator. The outer evaluation split always uses 42, whatever this value is |

## data

| Key          | Default                                                                  | Meaning                                  |
| ------------ | ------------------------------------------------------------------------ | ---------------------------------------- |
| `train_path` | `data/raw/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv`  | Training table. `--train` and `$IRES_TRAIN_PATH` take precedence |

## cv

| Key            | Default | Meaning                                                                                                   |
| -------------- | ------: | --------------------------------------------------------------------------------------------------------- |
| `n_splits`     |       5 | Outer folds of the cluster-grouped cross-validation, also used for the out-of-fold calibration            |
| `inner_splits` |       5 | Inner folds that produce the out-of-fold level-1 predictions for the level-2 stacker                      |

## kernel

Spectrum-kernel ridge regression, the sequence-similarity expert of level 1. The kernel between two sequences is
the cosine similarity of their k-mer count vectors raised to `power`.

| Key     | Default | Meaning                                                      |
| ------- | ------: | ------------------------------------------------------------ |
| `k`     |       6 | k-mer length                                                 |
| `power` |     3.0 | Exponent of the cosine similarity. Higher values favour close relatives |
| `lam`   |     0.3 | Ridge penalty                                                |

## pools

Discovery and classification of the assay background levels, see [method](method.md#assay-pool-model).

| Key                   | Default | Meaning                                                                                              |
| --------------------- | ------: | ---------------------------------------------------------------------------------------------------- |
| `eps`                 |    0.12 | DBSCAN radius in (myotubes, T cells) log2 space                                                      |
| `min_samples`         |       4 | DBSCAN core-point size                                                                               |
| `inactive_threshold`  |    -1.5 | Only rows below this log2 value in both myotubes and T cells are searched for pools                  |
| `min_pool_size`       |       5 | Clusters with fewer rows are not used as classes of the pool classifier                              |
| `max_iter`            |     150 | Boosting iterations of the pool classifier                                                           |
| `learning_rate`       |     0.1 | Learning rate of the pool classifier                                                                 |
| `max_leaf_nodes`      |       8 | Leaves per tree of the pool classifier                                                               |
| `min_samples_leaf`    |       3 | Minimum rows per leaf                                                                                |
| `l2_regularization`   |     1.0 | L2 penalty. Without it multiclass boosting collapsed to one class in some folds                      |
| `min_train_accuracy`  |     0.5 | A fit below this training accuracy is retried with ten times the penalty and half the learning rate  |
| `use_neighbour_votes` |    true | Adds the pool labels of the most similar training sequences as features                              |
| `vote_k`              |       6 | Number of neighbours that vote                                                                       |
| `vote_power`          |    10.0 | Exponent that sharpens the similarity weights of the votes                                           |
| `use_motif`           |    true | Adds the 63 sequence-element descriptors to the classifier input                                     |

## stack

Level-2 gradient boosting, one model per cell type, on the basic features, the pool offsets and the kernel
predictions.

| Key                 | Default | Meaning                    |
| ------------------- | ------: | -------------------------- |
| `max_iter`          |     400 | Boosting iterations        |
| `learning_rate`     |    0.04 | Learning rate              |
| `max_leaf_nodes`    |      15 | Leaves per tree            |
| `min_samples_leaf`  |       8 | Minimum rows per leaf      |
| `l2_regularization` |     1.0 | L2 penalty                 |

## active

Kernel expert trained on true actives (log2 above zero) only. Its prediction is blended into the level-2 output.

| Key           | Default                          | Meaning                                                                          |
| ------------- | -------------------------------- | -------------------------------------------------------------------------------- |
| `enabled`     | true                             | Switches the head off when false                                                 |
| `k`           | 6                                | k-mer length                                                                     |
| `power`       | 3.0                              | Kernel exponent                                                                  |
| `lam`         | 1.0                              | Ridge penalty                                                                    |
| `weight_grid` | `[0, 0.05, 0.1, 0.15, 0.2, 0.3]` | Candidate blend weights, chosen on out-of-fold predictions                       |
| `min_gain`    | 0.1                              | A non-zero weight must beat weight zero by this many points of the official score |
| `min_actives` | 10                               | A cell type with fewer actives gets a constant instead of a model                |

## calibration

Calibration of the kernel/pool stack when it is used alone. It uses one slope for all cell types, so ranks
within a fold do not change.

| Key          | Default                                                  | Meaning                                  |
| ------------ | -------------------------------------------------------- | ---------------------------------------- |
| `enabled`    | true                                                     | Skips the calibration when false         |
| `slope_grid` | `[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]` | Candidate slopes, chosen for S3      |

## trees

Tree heads of the ensemble, see [ensemble](ensemble.md#tree-heads).

| Key                    | Default | Meaning                                                                         |
| ---------------------- | ------: | ------------------------------------------------------------------------------- |
| `n_seeds`              |       3 | Seeds of each gradient-boosting head                                            |
| `inner_folds`          |       4 | Cluster-grouped folds that give the out-of-fold statistics for the z-scores     |
| `clip_low`             |    -1.0 | log2 floor of the clipped heads                                                 |
| `weight_full`          |     0.5 | Weight of the full-range heads in the head blend                                |
| `weight_clip`          |     0.5 | Weight of the clipped heads in the head blend                                   |
| `hgb_max_iter`         |     200 | Boosting iterations                                                             |
| `hgb_learning_rate`    |    0.04 | Learning rate                                                                   |
| `hgb_max_depth`        |       6 | Maximum tree depth                                                              |
| `hgb_min_samples_leaf` |      10 | Minimum rows per leaf                                                           |
| `hgb_l2_regularization`|     2.0 | L2 penalty                                                                      |
| `hgb_max_features`     |     0.5 | Share of features tried at each split                                           |
| `rf_n_estimators`      |     300 | Trees of the random forest                                                      |
| `rf_min_samples_leaf`  |       3 | Minimum rows per leaf                                                           |
| `rf_max_features`      |    0.33 | Share of features tried at each split                                           |

## lgbm

LightGBM heads of the ensemble, see [ensemble](ensemble.md#lightgbm-heads).

| Key                | Default | Meaning                                                                      |
| ------------------ | ------: | ---------------------------------------------------------------------------- |
| `n_seeds`          |       1 | Seeds of each head, averaged                                                 |
| `inner_folds`      |       4 | Cluster-grouped folds that give the out-of-fold scores for the blend         |
| `rounds`           |     400 | Boosting rounds                                                              |
| `learning_rate`    |    0.05 | Learning rate                                                                |
| `num_leaves`       |      15 | Leaves per tree                                                              |
| `min_data_in_leaf` |      20 | Minimum rows per leaf                                                        |
| `feature_fraction` |     0.3 | Share of features used by each tree                                          |
| `bagging_fraction` |     0.8 | Share of rows used by each tree                                              |
| `bagging_freq`     |       1 | Rows are resampled every this many rounds                                    |
| `lambda_l2`        |     5.0 | L2 penalty                                                                   |
| `n_jobs`           |      -1 | Processes that fit the heads in parallel, each model uses one thread         |

## ensemble

| Key            | Default | Meaning                                                                           |
| -------------- | ------: | --------------------------------------------------------------------------------- |
| `weight_trees` |     0.5 | Weight of the tree heads in the blend of z-scored scores. The stack gets the rest |
| `weight_lgbm`  |     0.5 | Weight of the LightGBM heads against that blend. Zero switches the heads off      |

## Environment variables

| Variable          | Meaning                                                                      |
| ----------------- | ---------------------------------------------------------------------------- |
| `IRES_TRAIN_PATH` | Location of the organizer training table, used when `--train` is not given   |
