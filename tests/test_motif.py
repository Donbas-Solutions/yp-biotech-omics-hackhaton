"""Sequence-element descriptors: known values on hand-checked sequences and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from ires_screen.features.motif import MOTIF_FEATURE_NAMES, motif_features


def row(seq: str) -> dict[str, float]:
    return dict(zip(MOTIF_FEATURE_NAMES, motif_features([seq])[0], strict=True))


def test_block_has_63_named_finite_columns():
    X = motif_features(["ACGT" * 50, "TTTT" * 100])
    assert X.shape == (2, 63) == (2, len(MOTIF_FEATURE_NAMES))
    assert len(set(MOTIF_FEATURE_NAMES)) == 63
    assert np.isfinite(X).all()


def test_hand_checked_sequence():
    f = row("TTTTTTTTTTCCCCCCATGGAAAAAAAAAT")  # 30 nt, one AUG at 0-based position 16
    assert f["n_aug"] == 1 and f["first_aug"] == f["last_aug"] == pytest.approx(16 / 30)
    assert f["run_y"] == 16 and f["run_c"] == 6 and f["run_a"] == 9
    assert f["kozak_last_m3"] == 0.0  # C three bases before the A of AUG
    assert f["kozak_last_p4"] == 1.0  # G right after the codon
    assert f["n_CCC"] == pytest.approx(4 / 30 * 1000)  # overlapping matches are counted
    assert f["h_T"] == pytest.approx(12 / 30)  # ten leading T, the T of AUG, the last base


def test_length_flags_mark_the_assay_windows():
    assert row("A" * 745)["is_740_750"] == 1.0 and row("A" * 745)["is_1000"] == 0.0
    assert row("A" * 1000)["is_1000"] == 1.0 and row("A" * 1000)["is_740_750"] == 0.0
    assert row("A" * 500)["is_740_750"] == 0.0


def test_sequence_without_start_codon_and_very_short_input():
    f = row("CCCCCCCCCCCCCCCCCCCC")
    assert f["n_aug"] == 0 and f["first_aug"] == 1.0 and f["kozak_first_p4"] == 0.0
    assert f["y20_to_aug"] == 300 and f["y20_max"] == 1.0
    assert np.isfinite(motif_features(["ACG"])).all()


def test_empty_sequence_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        motif_features([""])
