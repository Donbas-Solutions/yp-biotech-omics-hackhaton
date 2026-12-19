"""Ensemble of two pipelines: kernel/pool stack (``ires_screen``) + tree heads (``irespred``).

Why: on the common nested-cluster split the two models score ~35.5-35.9 / 75 each but make
different errors (kernel/pool: assay-background levels -> cell-type differences; trees on
composition, motif and structure features: active ranking). A 50/50 blend of their z-scored
out-of-fold scores reaches ~37.4-37.8 and beats the better model in every outer fold
(cluster-bootstrap gain +1.3, 90 % interval 0.6-1.9). See docs/ensemble.md.

    python -m ires_screen.ensemble train   [--train TSV] [--model models/ires_ensemble.joblib]
    python -m ires_screen.ensemble predict --input benchmark.csv --output submission_Team.csv

Needs ViennaRNA (``pip install -e ".[structure]"``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd

from ires_screen.config import Config, load_config
from ires_screen.data import log2_targets, make_submission, read_input, read_train, write_submission
from ires_screen.paths import REPO_ROOT, train_path
from ires_screen.pipeline import IRESPipeline, _calibration_oof

if TYPE_CHECKING:
    from irespred.data import FeatureSet

WEIGHT_TREES = 0.5  # weight of the tree-head model in the z-score blend
DEFAULT_MODEL = REPO_ROOT / "models" / "ires_ensemble.joblib"
DEFAULT_CACHE = REPO_ROOT / "models" / "feature_cache"  # git-ignored (models/*)


class EnsemblePipeline:
    def __init__(self, config: Config | None = None, w_trees: float = WEIGHT_TREES) -> None:
        self.config = config or Config()
        self.w_trees = w_trees

    def fit(
        self,
        df: pd.DataFrame,
        cache_dir: Path | None = DEFAULT_CACHE,
        *,
        features: FeatureSet | None = None,
    ) -> EnsemblePipeline:
        from irespred import model as tm

        cfg = self.config
        Y = log2_targets(df)
        # 1) kernel/pool stack; its out-of-fold raw predictions also give the z-score reference
        oof = _calibration_oof(df, cfg)
        self.base_ = IRESPipeline(cfg).fit(df, oof=oof)
        # the deployed raw score (level 2 plus the actives-only head), out of fold
        oof_raw = self.base_.fusion_.transform(*oof)
        self.mu_, self.sd_raw_ = np.nanmean(oof_raw, 0), np.nanstd(oof_raw, 0)
        # 2) tree heads (no RNA-seq descriptor head: keeps the ensemble free of extra data files)
        frame = df.reset_index(drop=True).copy()
        for j, cell in enumerate(
            ("mtubes", "tcell", "hepa")
        ):  # stratification columns of irespred.cv
            frame[f"active_{cell}"] = np.where(
                np.isnan(Y[:, j]), np.nan, (Y[:, j] > 0).astype(float)
            )
        self.trees_ = tm.IRESModel(seed=cfg.seed, use_shared=False)
        if features is not None and features.seqs != frame["sequence"].tolist():
            raise ValueError("Training feature order differs from the input")
        self.trees_.fit(frame, fs=features, cache_dir=cache_dir)
        # 3) calibrate the blend like the tree model does: centre on actives, then shrink
        u_oof = (1 - self.w_trees) * (
            oof_raw - self.mu_
        ) / self.sd_raw_ + self.w_trees * self.trees_.oof_u_
        self.centre_ = tm.active_centre(u_oof, Y)
        self.beta_ = tm.choose_beta(u_oof, Y, self.trees_.kappa_, self.trees_.sd_, self.centre_)
        self.oof_log2_ = tm.to_log2(
            u_oof, self.trees_.kappa_, self.trees_.sd_, self.beta_, self.centre_
        )
        return self

    def predict_log2(self, seqs: list[str], *, features: FeatureSet | None = None) -> np.ndarray:
        from irespred import data as td
        from irespred import model as tm

        z = (self.base_._predict_raw(seqs) - self.mu_) / self.sd_raw_
        fs = features if features is not None else td.build_features(seqs, ks=(1,))
        if features is not None and fs.seqs != seqs:
            raise ValueError("Prediction feature order differs from the input")
        u = (1 - self.w_trees) * z + self.w_trees * self.trees_.predict_u(fs)
        t = self.trees_
        return tm.to_log2(u, t.kappa_, t.sd_, self.beta_, self.centre_)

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train")
    t.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    t.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p = sub.add_parser("predict")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cfg = load_config(None)
        df = read_train(train_path(a.train, cfg.data.train_path))
        out = EnsemblePipeline(cfg).fit(df, a.cache).save(a.model)
        print(f"ensemble saved to {out}")
        return 0
    if a.output.resolve() in {Path(a.input).resolve(), a.model.resolve()}:
        raise SystemExit("Refusing to overwrite the input or the model")
    df_in = read_input(a.input)
    sub_df = EnsemblePipeline.load(a.model).predict_submission(df_in)
    if not sub_df[["guid", "sequence"]].equals(df_in[["guid", "sequence"]]):
        raise SystemExit("Submission keys differ from the input CSV")
    write_submission(sub_df, a.output)
    print(f"wrote {len(df_in)} predictions to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
