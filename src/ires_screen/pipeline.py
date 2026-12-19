"""End-to-end pipeline: fit, predict, cross-validate and persist."""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ires_screen.calibration import CommonSlopeCalibrator
from ires_screen.config import Config
from ires_screen.constants import LOG2_COLS
from ires_screen.cv import Fold, make_folds
from ires_screen.data import log2_targets, make_submission, normalize_sequence
from ires_screen.evaluation import PRIMARY_REPORT, EvaluationSplit, evaluation_split, score_oof
from ires_screen.fusion import ActiveFusion
from ires_screen.models.stack import TwoLevelRegressor
from ires_screen.scoring import ScoreReport
from ires_screen.utils import get_logger, git_commit, package_versions, seed_everything

log = get_logger(__name__)

MODEL_FORMAT_VERSION = 2


def _family(df: pd.DataFrame) -> np.ndarray | None:
    return df["family"].fillna("NA").to_numpy() if "family" in df.columns else None


@dataclass
class CVResult:
    """Out-of-fold predictions (log2) and the scores derived from them."""

    split: EvaluationSplit
    oof_raw: np.ndarray
    oof_calibrated: np.ndarray
    fold_calibrators: list  # CommonSlopeCalibrator (base) or EnsembleCalibration (ensemble)
    fold_scores: list[ScoreReport]
    reports: dict[str, ScoreReport]
    seconds: float
    started_at: str
    git_commit: str | None
    input_sha256: str | None
    model_type: str = "base"

    @property
    def folds(self) -> list[Fold]:
        return self.split.folds

    def oof_table(self) -> pd.DataFrame:
        """Held-out calibrated log2 predictions as ``guid,fold,log2_*`` (``check_cv`` format)."""
        table = self.split.manifest.copy()
        for j, column in enumerate(LOG2_COLS):
            table[column] = self.oof_calibrated[:, j]
        return table

    def to_dict(self, config: Config) -> dict:
        note = (
            "Local nested cluster CV. Primary score pools held-out predictions with fixed "
            "official thresholds. Fold and experimental reports use the same thresholds and "
            "are diagnostic."
        )
        if self.model_type == "ensemble":
            note += " Each blend calibration was fitted inside its outer training split only."
        elif config.calibration.enabled:
            note += " Each calibrator was fitted inside its outer training split only."
        else:
            note += " Calibration disabled (identity)."
        totals = [report.total for report in self.fold_scores]
        return {
            "model_type": self.model_type,
            **self.split.metadata(),
            "fold_summary": {
                "mean": float(np.mean(totals)),
                "sd_over_folds": float(np.std(totals, ddof=1)),
            },
            "folds": [
                {
                    "fold": i,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "calibrator": asdict(cal),
                    "scores": report.as_dict(),
                }
                for i, ((tr, te), cal, report) in enumerate(
                    zip(self.folds, self.fold_calibrators, self.fold_scores, strict=True), start=1
                )
            ],
            "primary_report": PRIMARY_REPORT,
            "experimental_reports": [name for name in self.reports if name != PRIMARY_REPORT],
            "started_at": self.started_at,
            "git_commit": self.git_commit,
            "input_sha256": self.input_sha256,
            "seed": config.seed,
            "seconds": round(self.seconds, 1),
            "reports": {k: v.as_dict() for k, v in self.reports.items()},
            "note": note,
            "config": config.to_dict(),
            "versions": package_versions(),
        }


def calibration_oof(df: pd.DataFrame, config: Config) -> tuple[np.ndarray, np.ndarray | None]:
    """Out-of-fold (main, actives-only head) predictions on the current training partition only."""
    seqs = df["sequence"].tolist()
    Y = log2_targets(df)
    groups = df["cluster"].to_numpy()
    folds = make_folds(Y, groups, config.cv.n_splits, config.seed, _family(df))
    oof = np.full(Y.shape, np.nan)
    oof_active = np.full(Y.shape, np.nan) if config.active.enabled else None
    for tr, te in folds:
        model = TwoLevelRegressor(config).fit([seqs[j] for j in tr], Y[tr], groups[tr])
        base, active = model.predict_heads([seqs[j] for j in te])
        oof[te] = base
        if oof_active is not None:
            oof_active[te] = active
    return oof, oof_active


def cross_validate(df: pd.DataFrame, config: Config) -> CVResult:
    """Hold out whole clusters from the complete fit, including calibration."""
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit()
    seed_everything(config.seed)
    t0 = time.perf_counter()
    Y = log2_targets(df)
    family = _family(df)
    split = evaluation_split(df, config.cv.n_splits)
    folds = split.folds
    oof = np.full(Y.shape, np.nan)
    oof_cal = np.full_like(oof, np.nan)
    calibrators = []
    fold_scores = []
    for i, (tr, te) in enumerate(folds, start=1):
        t1 = time.perf_counter()
        pipeline = IRESPipeline(config).fit(df.iloc[tr])
        oof[te] = pipeline.predict_raw(df["sequence"].iloc[te].tolist())
        oof_cal[te] = pipeline.calibrator_.transform(oof[te])
        calibrators.append(pipeline.calibrator_)
        fold_scores.append(score_oof(Y[te], oof_cal[te]))
        log.info(
            "fold %d/%d: train=%d test=%d (%.0fs)",
            i,
            len(folds),
            len(tr),
            len(te),
            time.perf_counter() - t1,
        )

    reports = {
        PRIMARY_REPORT: score_oof(Y, oof_cal),
        "all_raw_leaflet_rhi": score_oof(Y, oof),
    }
    if family is not None:
        pv = family == "Picornaviridae"
        if pv.sum() > 20:
            reports["picornaviridae_calibrated_leaflet_rhi"] = score_oof(Y[pv], oof_cal[pv])
    return CVResult(
        split,
        oof,
        oof_cal,
        calibrators,
        fold_scores,
        reports,
        time.perf_counter() - t0,
        started_at=started_at,
        git_commit=commit,
        input_sha256=df.attrs.get("input_sha256"),
    )


class IRESPipeline:
    """Trained model: two-level regressor + calibration, with provenance metadata."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()

    def fit(
        self, df: pd.DataFrame, oof: tuple[np.ndarray, np.ndarray | None] | None = None
    ) -> IRESPipeline:
        """Fit on a training table.

        Out-of-fold predictions of this table (computed here unless passed as ``oof``) choose the
        blend weight of the actives-only head and fit the calibrator. Held-out labels of an outer
        evaluation never reach either step.
        """
        cfg = self.config
        seed_everything(cfg.seed)
        seqs = df["sequence"].tolist()
        Y = log2_targets(df)
        groups = df["cluster"].to_numpy()

        self.fusion_ = ActiveFusion.identity()
        self.calibrator_ = CommonSlopeCalibrator.identity()
        if cfg.calibration.enabled or cfg.active.enabled:
            if oof is None:
                log.info("running cross-validation to choose the blend and the calibrator")
                oof = calibration_oof(df, cfg)
            oof_base, oof_active = oof
            if oof_active is not None:
                self.fusion_ = ActiveFusion.fit(
                    oof_base,
                    oof_active,
                    Y,
                    cfg.active.weight_grid,
                    cfg.calibration.slope_grid,
                    cfg.active.min_gain,
                )
                log.info("actives-only head weight: %.2f", self.fusion_.weight)
            if cfg.calibration.enabled:
                fused = self.fusion_.transform(oof_base, oof_active)
                self.calibrator_ = CommonSlopeCalibrator.fit(fused, Y, cfg.calibration.slope_grid)
                log.info(
                    "calibrator: slope=%.2f intercepts=%s",
                    self.calibrator_.slope,
                    np.round(self.calibrator_.intercepts, 3),
                )

        self.regressor_ = TwoLevelRegressor(cfg).fit(seqs, Y, groups)
        self.meta_ = {
            "format": MODEL_FORMAT_VERSION,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_train": len(df),
            "train_ids_sha256": hashlib.sha256(
                "\n".join(sorted(df["guid"].astype(str))).encode()
            ).hexdigest(),
            "git_commit": git_commit(),
            "versions": package_versions(),
            "config": cfg.to_dict(),
            "active_head_weight": self.fusion_.weight,
        }
        return self

    def predict_raw(self, seqs: list[str]) -> np.ndarray:
        base, active = self.regressor_.predict_heads([normalize_sequence(s) for s in seqs])
        return self.fusion_.transform(base, active)

    def predict_log2(self, seqs: list[str]) -> np.ndarray:
        """Calibrated log2 predictions, shape (n, 3) in the order mtubes, tcell, hepa."""
        return self.calibrator_.transform(self.predict_raw(seqs))

    def predict_submission(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """Submission-format table for an input with ``guid`` and ``sequence`` columns."""
        log2 = self.predict_log2(df_in["sequence"].tolist())
        return make_submission(df_in["guid"].tolist(), df_in["sequence"].tolist(), log2)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @staticmethod
    def load(path: str | Path) -> IRESPipeline:
        obj = joblib.load(path)
        if not isinstance(obj, IRESPipeline):
            raise TypeError(f"{path} does not contain an IRESPipeline (got {type(obj).__name__})")
        if obj.meta_.get("format") != MODEL_FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported model format {obj.meta_.get('format')}")
        saved = obj.meta_["versions"]
        now = package_versions()
        for lib in ("scikit-learn", "numpy", "scipy"):
            if saved.get(lib) != now.get(lib):
                warnings.warn(
                    f"model was trained with {lib}=={saved.get(lib)}, running {now.get(lib)}; "
                    "retrain if results look off",
                    stacklevel=2,
                )
        return obj
