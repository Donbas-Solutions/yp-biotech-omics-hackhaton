"""Typed, immutable configuration. Defaults here are mirrored in ``configs/default.yaml``."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ires_screen.constants import DEFAULT_SEED
from ires_screen.paths import DEFAULT_TRAIN_PATH


@dataclass(frozen=True)
class DataConfig:
    train_path: str = DEFAULT_TRAIN_PATH


@dataclass(frozen=True)
class CVConfig:
    #: Outer folds used for evaluation / out-of-fold calibration (grouped by identity cluster).
    n_splits: int = 5
    #: Inner folds used to build out-of-fold level-1 features for the stacker.
    inner_splits: int = 5


@dataclass(frozen=True)
class KernelConfig:
    """Spectrum-kernel ridge regression (level 1, sequence-similarity expert)."""

    k: int = 6
    power: float = 3.0
    lam: float = 0.3


@dataclass(frozen=True)
class PoolConfig:
    """Assay-pool discovery and classifier (level 1, batch-structure expert)."""

    eps: float = 0.12
    min_samples: int = 4
    inactive_threshold: float = -1.5
    min_pool_size: int = 5
    max_iter: int = 150
    learning_rate: float = 0.1
    max_leaf_nodes: int = 8
    min_samples_leaf: int = 3
    #: L2 regularisation of the classifier. Without it multiclass boosting occasionally collapses
    #: to a near-constant prediction when the features separate the pools almost perfectly.
    l2_regularization: float = 1.0
    #: The fit is retried with stronger regularisation when training accuracy is below this.
    min_train_accuracy: float = 0.5
    #: Neighbour votes: similarity-weighted pool labels of the most similar training sequences.
    use_neighbour_votes: bool = True
    vote_k: int = 6
    vote_power: float = 10.0
    #: Add the 63 sequence-element descriptors (``features/motif.py``) to the classifier input.
    use_motif: bool = True


@dataclass(frozen=True)
class StackConfig:
    """Gradient-boosting stacker (level 2), one model per cell type."""

    max_iter: int = 400
    learning_rate: float = 0.04
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 8
    l2_regularization: float = 1.0


@dataclass(frozen=True)
class ActiveHeadConfig:
    """Kernel expert trained on true actives only, blended in with a small weight.

    One regressor over all rows is dominated by the spread of the inactive sequences, so it says
    little about ordering *within* the actives (S2, S3). This head sees only actives. The blend
    weight (in units of standardised predictions) is chosen on out-of-fold predictions.
    """

    enabled: bool = True
    k: int = 6
    power: float = 3.0
    lam: float = 1.0
    weight_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
    #: A weight above zero must beat weight zero by this many points (out-of-fold, official score).
    min_gain: float = 0.1
    #: Cells with fewer actives than this fall back to a constant.
    min_actives: int = 10


@dataclass(frozen=True)
class CalibrationConfig:
    """Common slope preserves within-fold ranks. S3 can change."""

    enabled: bool = True
    slope_grid: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class TreesConfig:
    """Tree heads on composition, motif and ViennaRNA structure features (second ensemble member).

    Per cell type, gradient boosting and random forests are fitted on the full log2 range ("full")
    and on log2 clipped at ``clip_low`` ("clip"); heads are z-scored with out-of-fold statistics
    and averaged inside each group with the group weights below.
    """

    n_seeds: int = 3
    inner_folds: int = 4
    clip_low: float = -1.0
    weight_full: float = 0.5
    weight_clip: float = 0.5
    hgb_max_iter: int = 200
    hgb_learning_rate: float = 0.04
    hgb_max_depth: int = 6
    hgb_min_samples_leaf: int = 10
    hgb_l2_regularization: float = 2.0
    hgb_max_features: float = 0.5
    rf_n_estimators: int = 300
    rf_min_samples_leaf: int = 3
    rf_max_features: float = 0.33


@dataclass(frozen=True)
class LgbmConfig:
    """LightGBM heads on k-mer, motif and windowed folding features (third ensemble member).

    One regressor per cell type, fitted on the measured rows with the plain squared loss.
    ``inner_folds`` sets the grouped cross-validation that gives out-of-fold scores for the
    blend statistics and the output calibration.
    """

    n_seeds: int = 1
    inner_folds: int = 4
    rounds: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_data_in_leaf: int = 20
    feature_fraction: float = 0.3
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l2: float = 5.0
    n_jobs: int = -1


@dataclass(frozen=True)
class EnsembleConfig:
    """Blend of the kernel/pool stack, the tree heads and the LightGBM heads."""

    weight_trees: float = 0.5  # weight of the tree heads against the kernel/pool stack
    weight_lgbm: float = 0.5  # weight of the LightGBM heads against that blend, 0 switches them off


@dataclass(frozen=True)
class Config:
    seed: int = DEFAULT_SEED
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    kernel: KernelConfig = field(default_factory=KernelConfig)
    pools: PoolConfig = field(default_factory=PoolConfig)
    stack: StackConfig = field(default_factory=StackConfig)
    active: ActiveHeadConfig = field(default_factory=ActiveHeadConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    trees: TreesConfig = field(default_factory=TreesConfig)
    lgbm: LgbmConfig = field(default_factory=LgbmConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        return _from_dict(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _from_dict(cls: type, data: Mapping[str, Any]) -> Any:
    """Build a (nested) dataclass from a mapping; unknown keys are an error (catches typos)."""
    fields = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if dataclasses.is_dataclass(hint) and isinstance(value, Mapping):
            value = _from_dict(hint, value)
        elif typing.get_origin(hint) is tuple and isinstance(value, list | tuple):
            value = tuple(value)
        kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None) -> Config:
    """Load a YAML config, or return the built-in defaults when ``path`` is None."""
    return Config() if path is None else Config.from_yaml(path)
