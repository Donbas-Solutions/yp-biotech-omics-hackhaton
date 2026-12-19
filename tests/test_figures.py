from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ires_screen.config import Config
from ires_screen.data import log2_targets
from ires_screen.evaluation import PRIMARY_REPORT, evaluation_split, score_oof

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "figures.py"
REPORT_KEYS = (
    PRIMARY_REPORT,
    "kernel_pool_calibrated_leaflet_rhi",
    "tree_heads_calibrated_leaflet_rhi",
    "lgbm_heads_raw_leaflet_rhi",
)


@pytest.fixture(scope="module")
def figures():
    spec = importlib.util.spec_from_file_location("figures_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def case(synthetic_df):
    """A table, noisy held-out predictions and the report that describes them."""
    Y = log2_targets(synthetic_df)
    oof = Y + np.random.default_rng(1).normal(0, 0.3, Y.shape)
    split = evaluation_split(synthetic_df)
    scores = score_oof(Y, oof).as_dict()
    report = {
        "n_splits": len(split.folds),
        "split_sha256": split.fingerprint,
        "reports": dict.fromkeys(REPORT_KEYS, scores),
    }
    return synthetic_df, Y, oof, report


def test_predictions_that_reproduce_the_report_pass(figures, case):
    df, Y, oof, report = case
    figures.verify_predictions(df, Y, oof, report)


def test_a_changed_prediction_is_rejected(figures, case):
    df, Y, oof, report = case
    oof = oof.copy()
    oof[0, 0] += 5.0
    with pytest.raises(SystemExit, match="do not reproduce"):
        figures.verify_predictions(df, Y, oof, report)


def test_a_different_split_is_rejected(figures, case):
    df, Y, oof, report = case
    report["split_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="split"):
        figures.verify_predictions(df, Y, oof, report)


def test_every_figure_is_drawn_in_both_themes(figures, case, tmp_path):
    df, Y, oof, report = case
    for theme in figures.PALETTES:
        colors = figures.apply_theme(theme)
        figures.fig_data(df, Y, colors, tmp_path, theme)
        figures.fig_pools(df, Y, colors, tmp_path, theme, Config())
        figures.fig_results(report, oof, Y, colors, tmp_path, theme)
        figures.fig_differences(report, oof, Y, colors, tmp_path, theme)
        figures.fig_actives(report, oof, Y, colors, tmp_path, theme)
    names = sorted(path.name for path in tmp_path.glob("*.svg"))
    assert names == sorted(
        f"{figure}-{theme}.svg" for figure in figures.FIGURES for theme in figures.PALETTES
    )
