"""The kernel/pool stack + tree-head ensemble (needs ViennaRNA for the tree features)."""

import numpy as np
import pytest

pytest.importorskip("RNA")

from ires_screen.data import validate_submission
from ires_screen.ensemble import EnsemblePipeline


@pytest.fixture(scope="module")
def fitted(synthetic_df, small_config):
    return EnsemblePipeline(small_config).fit(synthetic_df, cache_dir=None)


def test_predictions_are_finite_log2(fitted, synthetic_df):
    out = fitted.predict_log2(synthetic_df["sequence"].tolist()[:20])
    assert out.shape == (20, 3) and np.isfinite(out).all()


def test_submission_contract_and_determinism(fitted, synthetic_df):
    head = synthetic_df.head(15)
    sub = fitted.predict_submission(head)
    validate_submission(sub)
    again = fitted.predict_submission(head)
    assert np.allclose(sub.iloc[:, 2:].to_numpy(), again.iloc[:, 2:].to_numpy())


def test_blend_weight_changes_the_ranking(fitted, synthetic_df):
    seqs = synthetic_df["sequence"].tolist()[:30]
    a = fitted.predict_log2(seqs)
    fitted.w_trees = 0.0
    try:
        b = fitted.predict_log2(seqs)
    finally:
        fitted.w_trees = 0.5
    assert not np.allclose(a, b)


@pytest.mark.slow
def test_cross_validation_reports_all_components(synthetic_df, small_config):
    from dataclasses import replace

    from ires_screen.config import CVConfig
    from ires_screen.ensemble import cross_validate

    cfg = replace(small_config, cv=CVConfig(n_splits=3, inner_splits=3))
    result = cross_validate(synthetic_df, cfg, cache_dir=None)
    assert result.model_type == "ensemble"
    assert len(result.fold_scores) == 3
    assert np.isfinite(result.oof_calibrated).all()
    assert {
        "kernel_pool_calibrated_leaflet_rhi",
        "tree_heads_calibrated_leaflet_rhi",
        "blend_single_calibrator_leaflet_rhi",
    } <= set(result.reports)
    assert result.to_dict(cfg)["model_type"] == "ensemble"
