from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ires_screen.data import (
    make_submission,
    normalize_sequence,
    read_input,
    read_train,
    validate_submission,
    write_submission,
)


def test_normalize_sequence():
    assert normalize_sequence(" acg u\nUa ") == "ACGTTA"


def test_read_input_rejects_the_empty_organizer_template(tmp_path):
    path = tmp_path / "template.csv"
    path.write_text("guid,sequence,rel_mtubes,rel_tcell,rel_hepa\n,,,,\n,,,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty guid or sequence"):
        read_input(path)


def test_read_input_rejects_duplicate_guids(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("guid,sequence\na,ACGT\na,TTTT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated guid"):
        read_input(path)


def test_read_input_requires_columns(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("id,seq\na,ACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_input(path)


def test_read_train_requires_columns(tmp_path):
    path = tmp_path / "train.tsv"
    path.write_text("guid\tsequence\na\tACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_train(path)


def test_make_submission_is_finite_positive_and_ordered():
    log2 = np.array([[0.0, 1.0, -1.0], [2.0, -3.0, 0.5]])
    out = make_submission(["a", "b"], ["ACGT", "TTTT"], log2)
    assert list(out.columns) == ["guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"]
    assert out.loc[0, "rel_mtubes"] == pytest.approx(1.0)
    assert out.loc[1, "rel_tcell"] == pytest.approx(0.125)
    assert (out[["rel_mtubes", "rel_tcell", "rel_hepa"]] > 0).all().all()


def test_make_submission_clips_extreme_values():
    out = make_submission(["a"], ["ACGT"], np.array([[1e9, -1e9, 0.0]]))
    assert np.isfinite(out[["rel_mtubes", "rel_tcell", "rel_hepa"]].to_numpy()).all()
    assert (out["rel_tcell"] > 0).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
def test_validate_submission_rejects_bad_values(bad):
    df = pd.DataFrame(
        {
            "guid": ["a"],
            "sequence": ["ACGT"],
            "rel_mtubes": [1.0],
            "rel_tcell": [bad],
            "rel_hepa": [1.0],
        }
    )
    with pytest.raises(ValueError):
        validate_submission(df)


def test_write_submission_roundtrip(tmp_path):
    out = make_submission(["a", "b"], ["ACGT", "TTTT"], np.zeros((2, 3)))
    path = write_submission(out, tmp_path / "sub" / "submission.csv")
    back = pd.read_csv(path)
    assert list(back.columns) == list(out.columns)
    assert back[["rel_mtubes", "rel_tcell", "rel_hepa"]].to_numpy() == pytest.approx(1.0)


@pytest.mark.data
def test_real_train_table_matches_the_documented_structure(real_train_path):
    df = read_train(real_train_path)
    assert len(df) == 1686
    assert df["cluster"].nunique() == 1522
    assert df["log2_hepa"].isna().sum() == 88
    assert df["sequence"].str.fullmatch("[ACGT]+").all()
    assert df["sequence"].str.len().between(300, 1000).all()
