"""The common outer partition and fixed-threshold scoring contract for all models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ires_screen.constants import LOG2_COLS, R_HI, R_LO
from ires_screen.cv import Fold, make_folds
from ires_screen.data import log2_targets
from ires_screen.scoring import ScoreReport, score

PROTOCOL = "nested_cluster_v2"
OUTER_SEED = 42
OUTER_FOLDS = 5
PRIMARY_REPORT = "all_calibrated_leaflet_rhi"


@dataclass
class EvaluationSplit:
    folds: list[Fold]
    manifest: pd.DataFrame
    fingerprint: str

    def metadata(self) -> dict:
        return {
            "protocol": PROTOCOL,
            "n_splits": len(self.folds),
            "split_seed": OUTER_SEED,
            "split_sha256": self.fingerprint,
            "aggregation": "pooled_oof",
            "thresholds": {"r_hi": R_HI, "r_lo": R_LO},
        }

    def align_predictions(self, frame: pd.DataFrame) -> np.ndarray:
        """Reject stale or incomplete external OOF files before scoring."""
        if list(frame) != ["guid", "fold", *LOG2_COLS]:
            raise ValueError("Expected guid,fold," + ",".join(LOG2_COLS))
        indexed = frame.set_index("guid")
        if not indexed.index.is_unique:
            raise ValueError("OOF contains duplicate guid values")
        expected = self.manifest.set_index("guid")
        if len(indexed) != len(expected) or not expected.index.isin(indexed.index).all():
            raise ValueError("OOF identifiers do not match the evaluation table")
        aligned = indexed.loc[expected.index]
        if not np.array_equal(aligned["fold"].to_numpy(), expected["fold"].to_numpy()):
            raise ValueError("OOF fold assignments do not match the common split")
        return log2_targets(aligned)


def evaluation_split(df: pd.DataFrame, n_splits: int = OUTER_FOLDS) -> EvaluationSplit:
    """Use the same held-out clusters even when a model changes its own random seed."""
    ids = df["guid"].astype(str)
    if df["guid"].isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("Evaluation requires nonempty unique guid values")
    if df["cluster"].isna().any():
        raise ValueError("Evaluation requires a cluster for every row")
    groups = df["cluster"].to_numpy()
    family = df["family"].fillna("NA").to_numpy() if "family" in df else None
    folds = make_folds(log2_targets(df), groups, n_splits, OUTER_SEED, family)
    assignments = np.zeros(len(df), dtype=int)
    for number, (train, held) in enumerate(folds, start=1):
        if (
            not len(held)
            or assignments[held].any()
            or np.intersect1d(groups[train], groups[held]).size
        ):
            raise ValueError("Invalid or overlapping outer folds")
        assignments[held] = number
    if not assignments.all():
        raise ValueError("Every row must be held out exactly once")
    manifest = pd.DataFrame({"guid": ids.to_numpy(), "fold": assignments})
    pairs = sorted(manifest.itertuples(index=False, name=None))
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    return EvaluationSplit(folds, manifest, digest)


def score_oof(truth: np.ndarray, predictions: np.ndarray) -> ScoreReport:
    """One pooled score on complete held-out log2 predictions with fixed S3 thresholds."""
    if not np.isfinite(predictions).all():
        raise ValueError("All OOF predictions must be finite")
    return score(truth, predictions)
