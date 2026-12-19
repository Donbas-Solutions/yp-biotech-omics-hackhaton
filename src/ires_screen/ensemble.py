"""Ensemble of two models: kernel/pool stack + tree heads on structure features.

Why: on the common nested-cluster split the two models score ~35.9-36.4 / 75 each but make
different errors (kernel/pool: assay-background levels -> cell-type differences; trees on
composition, motif and structure features: active ranking). A 50/50 blend of their z-scored
out-of-fold scores beats the better model in every outer fold. See docs/ensemble.md.

    ires-screen train                       # fits and saves models/ires_ensemble.joblib
    ires-screen predict --input benchmark.csv --output submission_Team.csv
    ires-screen evaluate                    # nested cluster CV of the ensemble

``python -m ires_screen.ensemble {train,predict}`` is an alias of the first two commands.
Needs ViennaRNA (declared in pyproject.toml and environment.yml).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ires_screen.config import Config
from ires_screen.data import log2_targets, make_submission
from ires_screen.evaluation import PRIMARY_REPORT, evaluation_split, score_oof
from ires_screen.paths import REPO_ROOT, default_model_path
from ires_screen.pipeline import CVResult, IRESPipeline, calibration_oof
from ires_screen.trees import data as tree_data
from ires_screen.trees import model as tree_model
from ires_screen.utils import get_logger, git_commit, seed_everything

log = get_logger(__name__)

DEFAULT_MODEL = default_model_path("ensemble")
DEFAULT_CACHE = REPO_ROOT / "models" / "feature_cache"  # git-ignored (models/*)


@dataclass(frozen=True)
class EnsembleCalibration:
    """Per-cell centre (mean blended score of the training actives) and the common shrinkage."""

    centre: list[float]
    beta: float


class EnsemblePipeline:
    def __init__(self, config: Config | None = None, w_trees: float | None = None) -> None:
        self.config = config or Config()
        self.w_trees = self.config.ensemble.weight_trees if w_trees is None else w_trees

    def fit(
        self,
        df: pd.DataFrame,
        cache_dir: Path | None = DEFAULT_CACHE,
        *,
        features: tree_data.FeatureSet | None = None,
    ) -> EnsemblePipeline:
        cfg = self.config
        Y = log2_targets(df)
        # 1) kernel/pool stack; its out-of-fold scores also give the z-score reference
        oof = calibration_oof(df, cfg)
        self.base_ = IRESPipeline(cfg).fit(df, oof=oof)
        # the deployed raw score (level 2 plus the actives-only head), out of fold
        oof_raw = self.base_.fusion_.transform(*oof)
        self.mu_, self.sd_raw_ = np.nanmean(oof_raw, 0), np.nanstd(oof_raw, 0)
        # 2) tree heads (no RNA-seq descriptor head: keeps the ensemble free of extra data files)
        frame = df.reset_index(drop=True)
        self.trees_ = tree_model.IRESModel(seed=cfg.seed, use_shared=False, config=cfg.trees)
        if features is not None and features.seqs != frame["sequence"].tolist():
            raise ValueError("Training feature order differs from the input")
        self.trees_.fit(frame, fs=features, cache_dir=cache_dir)
        # 3) calibrate the blend like the tree model does: centre on actives, then shrink
        u_oof = (1 - self.w_trees) * (oof_raw - self.mu_) / self.sd_raw_ + (
            self.w_trees * self.trees_.oof_u_
        )
        self.centre_ = tree_model.active_centre(u_oof, Y)
        self.beta_ = tree_model.choose_beta(
            u_oof, Y, self.trees_.kappa_, self.trees_.sd_, self.centre_
        )
        self.oof_log2_ = tree_model.to_log2(
            u_oof, self.trees_.kappa_, self.trees_.sd_, self.beta_, self.centre_
        )
        return self

    def components(
        self, seqs: list[str], *, features: tree_data.FeatureSet | None = None
    ) -> dict[str, np.ndarray]:
        """Scores of both members and of the blend, for diagnostics and cross-validation."""
        fs = features if features is not None else tree_data.build_features(seqs, ks=(1,))
        if features is not None and fs.seqs != seqs:
            raise ValueError("Prediction feature order differs from the input")
        trees = self.trees_
        z_base = (self.base_.predict_raw(seqs) - self.mu_) / self.sd_raw_
        u_trees = trees.predict_u(fs)
        u_blend = (1 - self.w_trees) * z_base + self.w_trees * u_trees
        return {
            "z_base": z_base,
            "u_trees": u_trees,
            "u_blend": u_blend,
            "log2": tree_model.to_log2(u_blend, trees.kappa_, trees.sd_, self.beta_, self.centre_),
            "log2_base": self.base_.predict_log2(seqs),
            "log2_trees": trees.predict_log2(fs),
        }

    def predict_log2(
        self, seqs: list[str], *, features: tree_data.FeatureSet | None = None
    ) -> np.ndarray:
        return self.components(seqs, features=features)["log2"]

    def predict_submission(self, df_in: pd.DataFrame) -> pd.DataFrame:
        seqs = df_in["sequence"].tolist()
        return make_submission(df_in["guid"].tolist(), seqs, self.predict_log2(seqs))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: Path) -> EnsemblePipeline:
        obj = joblib.load(path)
        if not isinstance(obj, EnsemblePipeline):
            raise TypeError(f"{path} is not an EnsemblePipeline")
        return obj


def cross_validate(
    df: pd.DataFrame, config: Config, cache_dir: Path | None = DEFAULT_CACHE
) -> CVResult:
    """Nested cluster CV of the ensemble on the common outer split (same protocol as the base).

    Every outer fold refits everything, including the kernel/pool calibration and the blend
    calibration, on its training part only. Folding features are computed once for all rows.
    """
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit()
    seed_everything(config.seed)
    t0 = time.perf_counter()
    Y = log2_targets(df)
    seqs = df["sequence"].tolist()
    split = evaluation_split(df, config.cv.n_splits)
    fs = (
        tree_data.cached_features(seqs, cache_dir, ks=(1,))
        if cache_dir
        else tree_data.build_features(seqs, ks=(1,))
    )
    keys = ("z_base", "u_trees", "u_blend", "log2", "log2_base", "log2_trees")
    out = {k: np.full(Y.shape, np.nan) for k in keys}
    calibrators, fold_scores = [], []
    for i, (tr, te) in enumerate(split.folds, start=1):
        t1 = time.perf_counter()
        ens = EnsemblePipeline(config).fit(
            df.iloc[tr].reset_index(drop=True), cache_dir=None, features=fs.take(tr)
        )
        part = ens.components([seqs[j] for j in te], features=fs.take(te))
        for k in keys:
            out[k][te] = part[k]
        calibrators.append(EnsembleCalibration([float(c) for c in ens.centre_], float(ens.beta_)))
        fold_scores.append(score_oof(Y[te], part["log2"]))
        log.info(
            "fold %d/%d: train=%d test=%d (%.0fs)",
            i,
            len(split.folds),
            len(tr),
            len(te),
            time.perf_counter() - t1,
        )

    # An optimistic variant, shown for comparison with single-calibrator evaluations: one centre
    # and one shrinkage fitted on all pooled out-of-fold scores (the labels it sees are the test).
    kappa = np.array([np.nanmean(np.where(Y[:, j] > 0, Y[:, j], np.nan)) for j in range(3)])
    sd = np.nanstd(Y, axis=0)
    centre = tree_model.active_centre(out["u_blend"], Y)
    beta = tree_model.choose_beta(out["u_blend"], Y, kappa, sd, centre)
    reports = {
        PRIMARY_REPORT: score_oof(Y, out["log2"]),
        "all_raw_leaflet_rhi": score_oof(Y, out["u_blend"]),
        "kernel_pool_calibrated_leaflet_rhi": score_oof(Y, out["log2_base"]),
        "tree_heads_calibrated_leaflet_rhi": score_oof(Y, out["log2_trees"]),
        "blend_single_calibrator_leaflet_rhi": score_oof(
            Y, tree_model.to_log2(out["u_blend"], kappa, sd, beta, centre)
        ),
    }
    family = df["family"].fillna("NA").to_numpy() if "family" in df.columns else None
    if family is not None and (family == "Picornaviridae").sum() > 20:
        pv = family == "Picornaviridae"
        reports["picornaviridae_calibrated_leaflet_rhi"] = score_oof(Y[pv], out["log2"][pv])
    return CVResult(
        split,
        out["u_blend"],
        out["log2"],
        calibrators,
        fold_scores,
        reports,
        time.perf_counter() - t0,
        started_at=started_at,
        git_commit=commit,
        input_sha256=df.attrs.get("input_sha256"),
        model_type="ensemble",
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m ires_screen.ensemble {train,predict}``: the shared CLI with this model type."""
    from ires_screen.cli import main as cli_main

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in {"train", "predict"}:
        raise SystemExit("usage: python -m ires_screen.ensemble {train,predict} [options]")
    return cli_main([args[0], "--model-type", "ensemble", *args[1:]])


if __name__ == "__main__":
    sys.exit(main())
