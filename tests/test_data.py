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
    with pytest.raises(ValueError, match="header must contain the columns guid and sequence"):
        read_input(path)


@pytest.mark.parametrize(
    "row", ["", "   ,text", "id ,text", "id, text", "id,text,extra", "id", '"oops']
)
def test_read_input_rejects_invalid_layout_or_keys(tmp_path, row):
    path = tmp_path / "input.csv"
    path.write_text("guid,sequence\n" + row, encoding="utf-8")
    with pytest.raises(ValueError):
        read_input(path)


def test_read_input_preserves_literal_keys(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(
        'guid,sequence,rel_mtubes,rel_tcell,rel_hepa\n0001,NA,,,\nNA,"one,two",,,\n',
        encoding="utf-8-sig",
    )
    frame = read_input(path)
    assert frame.guid.tolist() == ["0001", "NA"]
    assert frame.sequence.tolist() == ["NA", "one,two"]


def test_empty_train_value_is_not_converted_to_text(tmp_path):
    path = tmp_path / "input.tsv"
    path.write_text(
        "guid\tsequence\tcluster\tlog2_mtubes\tlog2_tcell\tlog2_hepa\na\t\t1\t0\t0\t0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty sequences"):
        read_train(path)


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


@pytest.mark.parametrize("failure", ["partial", "corrupt", "wrong_keys"])
def test_bad_export_preserves_previous_file_and_cleans_up(tmp_path, monkeypatch, failure):
    dest = tmp_path / "output.csv"
    dest.write_bytes(b"previous")
    frame = make_submission(["001"], ["text"], np.zeros((1, 3)))

    def broken_export(stream, **kwargs):
        if failure == "wrong_keys":
            stream.write(",".join(frame.columns) + "\nother,text,1,1,1\n")
            return
        stream.write("partial")
        if failure == "partial":
            raise OSError("interrupted")

    monkeypatch.setattr(frame, "to_csv", broken_export)
    with pytest.raises((OSError, ValueError)):
        write_submission(frame, dest)
    assert dest.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.data
def test_real_train_table_matches_the_documented_structure(real_train_path):
    df = read_train(real_train_path)
    assert len(df) == 1686
    assert df["cluster"].nunique() == 1522
    assert df["log2_hepa"].isna().sum() == 88
    assert df["sequence"].str.fullmatch("[ACGT]+").all()
    assert df["sequence"].str.len().between(300, 1000).all()


@pytest.mark.parametrize(
    ("text", "suffix"),
    [
        ("guid,sequence\nid1,ACGT\nid2,GGCC\n", ".csv"),
        ("sequence,guid\nACGT,id1\nGGCC,id2\n", ".csv"),
        ("guid,sequence,note,rel_mtubes\nid1,ACGT,x,\nid2,GGCC,y,\n", ".csv"),
        ("guid;sequence\nid1;ACGT\nid2;GGCC\n", ".csv"),
        ("GUID , Sequence \r\nid1,ACGT\r\nid2,GGCC\r\n\r\n", ".csv"),
        ("guid\tsequence\nid1\tACGT\nid2\tGGCC\n", ".tsv"),
    ],
)
def test_read_input_finds_the_two_columns_by_name(tmp_path, text, suffix):
    path = tmp_path / f"benchmark{suffix}"
    path.write_text(text, encoding="utf-8-sig", newline="")
    frame = read_input(path)
    assert list(frame.columns) == ["guid", "sequence"]
    assert frame.guid.tolist() == ["id1", "id2"]
    assert frame.sequence.tolist() == ["ACGT", "GGCC"]


@pytest.mark.parametrize(
    "text",
    [
        "guid,seq\na,ACGT\n",  # no sequence column
        "guid,sequence,sequence\na,ACGT,ACGT\n",  # ambiguous
        "guid,sequence,x\na,ACGT\n",  # ragged row
        "guid,sequence\na,ACGT\na,GGCC\n",  # duplicated key
    ],
)
def test_read_input_still_rejects_unusable_files(tmp_path, text):
    path = tmp_path / "benchmark.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_input(path)
