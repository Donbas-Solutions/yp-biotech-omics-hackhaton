"""The kernel/pool stack, tree-head and LightGBM-head ensemble (needs ViennaRNA)."""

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
        "lgbm_heads_raw_leaflet_rhi",
        "two_member_calibrated_leaflet_rhi",
    } <= set(result.reports)
    assert result.to_dict(cfg)["model_type"] == "ensemble"


def test_lgbm_stage_blends_and_recalibrates(fitted, synthetic_df):
    parts = fitted.components(synthetic_df["sequence"].tolist()[:25])
    assert {"raw_lgbm", "u_final", "log2_core"} <= set(parts)
    assert np.isfinite(parts["log2"]).all()
    assert not np.allclose(parts["log2"], parts["log2_core"])
    for j in range(3):
        for member in ("log2_core", "raw_lgbm"):
            rho = np.corrcoef(
                np.argsort(np.argsort(parts["log2"][:, j])),
                np.argsort(np.argsort(parts[member][:, j])),
            )[0, 1]
            assert rho > 0
    assert fitted.final_beta_ > 0 and np.isfinite(fitted.final_centre_).all()


def test_model_without_lgbm_heads_predicts_the_two_member_blend(fitted, synthetic_df):
    """Covers w_lgbm = 0 and models that were saved before the LightGBM heads existed."""
    seqs = synthetic_df["sequence"].tolist()[:12]
    heads, fitted.lgbm_ = fitted.lgbm_, None
    try:
        parts = fitted.components(seqs)
    finally:
        fitted.lgbm_ = heads
    assert "raw_lgbm" not in parts
    assert np.allclose(parts["log2"], parts["log2_core"])


def test_features_computed_on_demand_match_attached_ones(fitted, synthetic_df):
    from ires_screen.ensemble import attach_lgbm_features
    from ires_screen.trees import data as tree_data

    seqs = synthetic_df["sequence"].tolist()[:10]
    attached = attach_lgbm_features(tree_data.build_features(seqs, ks=(1,)))
    assert np.allclose(
        fitted.predict_log2(seqs), fitted.predict_log2(seqs, features=attached), atol=1e-6
    )
