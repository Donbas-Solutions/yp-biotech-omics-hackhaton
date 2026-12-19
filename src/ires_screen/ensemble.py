"""Ensemble of the kernel/pool stack, the tree heads and the LightGBM heads.

The models make different errors: the kernel/pool stack captures assay-background levels and
so cell-type differences, while the tree heads on composition, motif and structure features rank
the active sequences better. The first two are averaged on z-scored out-of-fold scores and
calibrated once. The LightGBM heads on k-mer, motif and windowed folding features are blended
with that result and the output is calibrated again. See docs/ensemble.md for the evidence.

    ires-screen train
    ires-screen predict --input benchmark.csv --output submission_Team.csv
    ires-screen evaluate

``python -m ires_screen.ensemble {train,predict}`` is an alias of the first two commands.
ViennaRNA is required for the structure features.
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
from ires_screen.lgbm import features as lgbm_features
from ires_screen.lgbm.model import LgbmModel
from ires_screen.paths import REPO_ROOT, default_model_path
from ires_screen.pipeline import CVResult, IRESPipeline, calibration_oof
from ires_screen.trees import data as tree_data
from ires_screen.trees import model as tree_model
from ires_screen.utils import get_logger, git_commit, seed_everything

log = get_logger(__name__)

DEFAULT_MODEL = default_model_path("ensemble")
DEFAULT_CACHE = REPO_ROOT / "models" / "feature_cache"  # git-ignored (models/*)
# Shrinkage grid of the output calibration of the three-member blend. Its input is already on
# the scale of the calibrated two-member blend, so the optimum sits near one.
FINAL_BETA_GRID = np.linspace(0.1, 1.5, 29)


def attach_lgbm_features(
    fs: tree_data.FeatureSet, cache_dir: Path | None = None
) -> tree_data.FeatureSet:
    """``fs`` with the LightGBM feature block in ``extra['lgbm']``, computed when it is missing."""
    if "lgbm" in fs.extra:
        return fs
    block = lgbm_features.cached(fs.seqs, cache_dir)
    return tree_data.FeatureSet(fs.seqs, fs.hand, fs.kmer, {**fs.extra, "lgbm": block})


@dataclass(frozen=True)
class EnsembleCalibration:
    """Per-cell centre (mean blended score of the training actives) and the common shrinkage."""

    centre: list[float]
    beta: float


class EnsemblePipeline:
    def __init__(
        self,
        config: Config | None = None,
        w_trees: float | None = None,
        w_lgbm: float | None = None,
    ) -> None:
        self.config = config or Config()
        self.w_trees = self.config.ensemble.weight_trees if w_trees is None else w_trees
        self.w_lgbm = self.config.ensemble.weight_lgbm if w_lgbm is None else w_lgbm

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
        self.oof_log2_core_ = tree_model.to_log2(
            u_oof, self.trees_.kappa_, self.trees_.sd_, self.beta_, self.centre_
        )
        self.oof_log2_ = self.oof_log2_core_
        # 4) LightGBM heads, blended with the calibrated two-member result and calibrated again
        self.lgbm_ = None
        if self.w_lgbm > 0:
            if features is not None and "lgbm" in features.extra:
                block = features.extra["lgbm"]
            else:
                block = lgbm_features.cached(frame["sequence"].tolist(), cache_dir)
            self.lgbm_ = LgbmModel(cfg.lgbm, cfg.seed).fit(block, Y, frame["cluster"].to_numpy())
            self._fit_final(Y)
        return self

    def _mix(self, core: np.ndarray, raw: np.ndarray) -> np.ndarray:
        """Weighted average of the two members, each standardised with one global shift and scale.

        A single shift and scale per member keeps every within-cell ranking and the differences
        between cell types of that member, so the blend does not favour the member with the
        larger spread.
        """
        (m_core, s_core), (m_raw, s_raw) = self.core_stats_, self.lgbm_stats_
        return (1 - self.w_lgbm) * (core - m_core) / s_core + self.w_lgbm * (raw - m_raw) / s_raw

    def _fit_final(self, Y: np.ndarray) -> None:
        core, raw = self.oof_log2_core_, self.lgbm_.oof_raw_
        self.core_stats_ = (float(np.mean(core)), float(np.std(core)))
        self.lgbm_stats_ = (float(np.nanmean(raw)), float(np.nanstd(raw)))
        mixed = self._mix(core, raw)
        self.mix_sd_ = float(np.std(mixed))
        u = mixed / self.mix_sd_
        # Same output calibration as the tree model, with one scale for all cell types: the
        # members already carry the cell-type scales, and one scale keeps their differences.
        self.final_sd_ = np.full(Y.shape[1], self.core_stats_[1])
        kappa = self.trees_.kappa_
        self.final_centre_ = tree_model.active_centre(u, Y)
        self.final_beta_ = tree_model.choose_beta(
            u, Y, kappa, self.final_sd_, self.final_centre_, grid=FINAL_BETA_GRID
        )
        self.oof_log2_ = tree_model.to_log2(
            u, kappa, self.final_sd_, self.final_beta_, self.final_centre_
        )

    def components(
        self, seqs: list[str], *, features: tree_data.FeatureSet | None = None
    ) -> dict[str, np.ndarray]:
        """Scores of every member and of the blends, for diagnostics and cross-validation."""
        fs = features if features is not None else tree_data.build_features(seqs, ks=(1,))
        if features is not None and fs.seqs != seqs:
            raise ValueError("Prediction feature order differs from the input")
        trees = self.trees_
        z_base = (self.base_.predict_raw(seqs) - self.mu_) / self.sd_raw_
        u_trees = trees.predict_u(fs)
        u_blend = (1 - self.w_trees) * z_base + self.w_trees * u_trees
        core = tree_model.to_log2(u_blend, trees.kappa_, trees.sd_, self.beta_, self.centre_)
        out = {
            "z_base": z_base,
            "u_trees": u_trees,
            "u_blend": u_blend,
            "log2": core,
            "log2_core": core,
            "log2_base": self.base_.predict_log2(seqs),
            "log2_trees": trees.predict_log2(fs),
        }
        if getattr(self, "lgbm_", None) is not None:
            block = fs.extra["lgbm"] if "lgbm" in fs.extra else lgbm_features.build(seqs)
            raw = self.lgbm_.predict_raw(block)
            u_final = self._mix(core, raw) / self.mix_sd_
            out["raw_lgbm"] = raw
            out["u_final"] = u_final
            out["log2"] = tree_model.to_log2(
                u_final, trees.kappa_, self.final_sd_, self.final_beta_, self.final_centre_
            )
        return out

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

    Every outer fold refits everything, including the kernel/pool calibration, the LightGBM heads
    and both blend calibrations, on its training part only. Folding features are computed once
    for all rows.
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
    use_lgbm = config.ensemble.weight_lgbm > 0
    if use_lgbm:
        fs = attach_lgbm_features(fs, cache_dir)
    out: dict[str, np.ndarray] = {}
    calibrators, fold_scores = [], []
    for i, (tr, te) in enumerate(split.folds, start=1):
        t1 = time.perf_counter()
        ens = EnsemblePipeline(config).fit(
            df.iloc[tr].reset_index(drop=True), cache_dir=None, features=fs.take(tr)
        )
        part = ens.components([seqs[j] for j in te], features=fs.take(te))
        for k, v in part.items():
            out.setdefault(k, np.full(Y.shape, np.nan))[te] = v
        centre, beta = (
            (ens.final_centre_, ens.final_beta_) if use_lgbm else (ens.centre_, ens.beta_)
        )
        calibrators.append(EnsembleCalibration([float(c) for c in centre], float(beta)))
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
    if use_lgbm:
        u_pooled, sd_pooled, grid = (
            out["u_final"],
            np.full(3, out["log2_core"].std()),
            FINAL_BETA_GRID,
        )
    else:
        u_pooled, sd_pooled, grid = out["u_blend"], sd, None
    centre = tree_model.active_centre(u_pooled, Y)
    beta = tree_model.choose_beta(u_pooled, Y, kappa, sd_pooled, centre, grid=grid)
    reports = {
        PRIMARY_REPORT: score_oof(Y, out["log2"]),
        "all_raw_leaflet_rhi": score_oof(Y, u_pooled),
        "kernel_pool_calibrated_leaflet_rhi": score_oof(Y, out["log2_base"]),
        "tree_heads_calibrated_leaflet_rhi": score_oof(Y, out["log2_trees"]),
        "blend_single_calibrator_leaflet_rhi": score_oof(
            Y, tree_model.to_log2(u_pooled, kappa, sd_pooled, beta, centre)
        ),
    }
    if use_lgbm:
        reports["lgbm_heads_raw_leaflet_rhi"] = score_oof(Y, out["raw_lgbm"])
        reports["two_member_calibrated_leaflet_rhi"] = score_oof(Y, out["log2_core"])
    family = df["family"].fillna("NA").to_numpy() if "family" in df.columns else None
    if family is not None and (family == "Picornaviridae").sum() > 20:
        pv = family == "Picornaviridae"
        reports["picornaviridae_calibrated_leaflet_rhi"] = score_oof(Y[pv], out["log2"][pv])
    return CVResult(
        split,
        u_pooled,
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
