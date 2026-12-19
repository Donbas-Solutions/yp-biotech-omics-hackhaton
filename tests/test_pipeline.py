"""End-to-end behaviour on synthetic data: leakage-free CV, determinism, persistence, contract."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from ires_screen.data import log2_targets, validate_submission
from ires_screen.pipeline import IRESPipeline, cross_validate
from ires_screen.scoring import score


@pytest.fixture(scope="module")
def cv_result(synthetic_df, small_config):
    return cross_validate(synthetic_df, small_config)


def test_cross_validation_learns_the_synthetic_structure(cv_result):
    report = cv_result.reports["all_calibrated"]
    assert report.s1 > 12  # the motif carriers are found (max 21)
    assert report.s4 > 5  # and background levels differ between cell types
    assert np.isfinite(cv_result.oof_raw).all()
    assert set(cv_result.reports) >= {"all_raw", "all_calibrated", "picornaviridae_calibrated"}


def test_calibration_preserves_ranking_within_each_fold(cv_result, synthetic_df):
    # Different outer fits can change the relative order across folds.
    truth = log2_targets(synthetic_df)
    for (_, te), cal in zip(cv_result.folds, cv_result.fold_scores, strict=True):
        raw = score(truth[te], cv_result.oof_raw[te])
        assert cal.s1 == pytest.approx(raw.s1)
        assert cal.s2 == pytest.approx(raw.s2)
        assert cal.s4 == pytest.approx(raw.s4)


def test_outer_labels_never_enter_calibration(synthetic_df, small_config, monkeypatch):
    import ires_screen.pipeline as module

    fixed = module.make_folds(
        log2_targets(synthetic_df), synthetic_df.cluster, 3, small_config.seed, synthetic_df.family
    )
    original = module.make_folds

    def fixed_outer(Y, *args):
        return fixed if len(Y) == len(synthetic_df) else original(Y, *args)

    monkeypatch.setattr(module, "make_folds", fixed_outer)
    tr, te = fixed[0]
    expected = IRESPipeline(small_config).fit(synthetic_df.iloc[tr])
    changed = synthetic_df.copy()
    changed.loc[te, "log2_mtubes"] = 100.0
    result = cross_validate(changed, small_config)
    assert result.fold_calibrators[0] == expected.calibrator_
    np.testing.assert_allclose(
        result.oof_calibrated[te], expected.predict_log2(synthetic_df.sequence.iloc[te].tolist())
    )


def test_pipeline_fit_predict_contract(synthetic_df, small_config, cv_result):
    train, test = synthetic_df.iloc[:200], synthetic_df.iloc[200:]
    model = IRESPipeline(small_config).fit(train)
    sub = model.predict_submission(test[["guid", "sequence"]])
    validate_submission(sub)
    assert sub["guid"].tolist() == test["guid"].tolist()
    assert sub["sequence"].tolist() == test["sequence"].tolist()
    truth = log2_targets(test)
    assert spearmanr(np.log2(sub["rel_mtubes"]), truth[:, 0]).statistic > 0.7


def test_training_is_deterministic(synthetic_df, small_config):
    a = (
        IRESPipeline(small_config)
        .fit(synthetic_df.iloc[:150])
        .predict_log2(synthetic_df.sequence[150:].tolist())
    )
    b = (
        IRESPipeline(small_config)
        .fit(synthetic_df.iloc[:150])
        .predict_log2(synthetic_df.sequence[150:].tolist())
    )
    assert np.array_equal(a, b)


def test_save_load_roundtrip(tmp_path, synthetic_df, small_config):
    model = IRESPipeline(small_config).fit(synthetic_df.iloc[:150])
    path = model.save(tmp_path / "m" / "model.joblib")
    loaded = IRESPipeline.load(path)
    seqs = synthetic_df.sequence[150:].tolist()
    assert np.array_equal(model.predict_log2(seqs), loaded.predict_log2(seqs))
    assert loaded.meta_["n_train"] == 150
    assert "scikit-learn" in loaded.meta_["versions"]


def test_load_rejects_foreign_objects(tmp_path):
    import joblib

    path = tmp_path / "x.joblib"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(TypeError):
        IRESPipeline.load(path)


def test_predictions_are_robust_to_odd_sequences(synthetic_df, small_config):
    model = IRESPipeline(small_config).fit(synthetic_df.iloc[:150])
    odd = ["ACGU" * 100, "acgt" * 100, "N" * 400, "ACGT"]
    out = model.predict_log2(odd)
    assert out.shape == (4, 3) and np.isfinite(out).all()
    assert np.allclose(out[0], model.predict_log2(["ACGT" * 100])[0])  # U == T, case-insensitive
    assert np.allclose(out[0], out[1])
