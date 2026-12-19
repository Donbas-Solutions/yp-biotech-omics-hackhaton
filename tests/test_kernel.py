from __future__ import annotations

import numpy as np
import pytest

from ires_screen.models.kernel import SpectrumKRR


def test_krr_interpolates_training_data_and_handles_missing_targets(synthetic_df):
    seqs = synthetic_df["sequence"].tolist()[:60]
    y = synthetic_df[["log2_mtubes", "log2_hepa"]].to_numpy()[:60].copy()
    y[:10, 1] = np.nan
    model = SpectrumKRR(k=4, power=3.0, lam=1e-3).fit(seqs, y)
    pred = model.predict(seqs)
    assert pred.shape == (60, 2)
    assert np.isfinite(pred).all()
    assert np.abs(pred[:, 0] - y[:, 0]).max() < 0.1  # near-interpolation with tiny ridge
    ok = np.isfinite(y[:, 1])
    assert np.abs(pred[ok, 1] - y[ok, 1]).max() < 0.1


def test_krr_prediction_for_sequence_without_valid_kmers_is_the_mean():
    seqs = ["ACGTACGTACGT", "TTGCATTGCATT", "GGGAAACCCTTT"]
    y = np.array([1.0, 2.0, 3.0])
    model = SpectrumKRR(k=4, lam=0.5).fit(seqs, y)
    assert model.predict(["NNNNNNNN"])[0, 0] == pytest.approx(2.0)
