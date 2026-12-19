"""Regression tests for label isolation, bonus scoring and the optional CSV layouts."""

import numpy as np
import pandas as pd
import pytest

from ires_screen.bonus import main, predict, read_hepa, specialist
from ires_screen.scoring import bonus_score, score
from irespred import model as trees
from irespred.cv import make_splits
from irespred.data import FeatureSet


def test_read_only_hepa(tmp_path):
    source = tmp_path / "measurements.tsv"
    source.write_text(
        "guid\tsequence\tcluster\trel_hepa\trel_tcell\tactive_mtubes\tlog2_hepa\tactive_hepa\n"
        "01\tau\t1\t2\tbroken\t1\t-99\t0\n"
        "02\tGC\t2\t\t1\t1\t20\t1\n"
        "03\tGG\t3\t1\t1\t0\t30\t1\n"
    )
    frame = read_hepa(source)
    assert set(frame) == {"guid", "sequence", "cluster", "log2_hepa", "active_hepa"}
    assert frame.guid.tolist() == ["01", "03"]
    assert frame.sequence.tolist() == ["AT", "GG"]
    assert frame.log2_hepa.tolist() == [1, 0]
    assert frame.active_hepa.tolist() == [1, 0]


@pytest.mark.parametrize("ratio", ["0", "-1", "inf", "oops"])
def test_invalid_label(tmp_path, ratio):
    path = tmp_path / "train.tsv"
    path.write_text(f"guid\tsequence\tcluster\trel_hepa\na\tAT\t1\t{ratio}\n")
    with pytest.raises(ValueError):
        read_hepa(path)


def test_isolated_folds(synthetic_df):
    model = specialist()
    assert model.cells == ("hepa",) and not model.use_shared
    frame = synthetic_df[["cluster"]].copy()
    frame["active_hepa"] = synthetic_df.log2_hepa > 0
    folds = make_splits(frame, cells=model.cells)[0]
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(frame)))
    for tr, te in folds:
        assert set(frame.cluster.iloc[tr]).isdisjoint(frame.cluster.iloc[te])


def test_fit_uses_only_one_target(synthetic_df, monkeypatch):
    monkeypatch.setitem(trees.HGB_PARAMS, "max_iter", 2)
    monkeypatch.setitem(trees.RF_PARAMS, "n_estimators", 3)
    monkeypatch.setitem(trees.RF_PARAMS, "n_jobs", 1)
    frame = synthetic_df[["cluster", "log2_hepa"]].copy()
    frame["active_hepa"] = frame.log2_hepa > 0
    features = FeatureSet(synthetic_df.sequence.tolist(), synthetic_df[["length"]], {})
    model = specialist().fit(frame, fs=features)
    assert model.heads_.cells == ("hepa",)
    assert not model.heads_.shared
    assert model.oof_log2_.shape == (len(frame), 1)
    assert np.isfinite(model.predict_log2(features)).all()


def test_bonus_matches_rescaled_main_blocks():
    y = np.array([-1, 0, 0.2, 0.4, 0.6])
    p = np.array([-1, 0.3, 0.1, 0.6, 0.4])
    hepa = score(np.column_stack([y] * 3), np.column_stack([p] * 3)).cells["hepa"]
    bonus = bonus_score(y, p)
    assert bonus["total"] == pytest.approx(3 * (hepa.s1 / 7 + hepa.s2 / 6 + hepa.s3 / 5))


def test_bonus_scale():
    y = np.array([-1, 0, 1, 2, 3])
    perfect = bonus_score(y, y)
    assert perfect["total"] == pytest.approx(9)
    assert perfect["S3"] == pytest.approx(3)
    assert bonus_score(y, -y)["total"] == pytest.approx(0)
    assert bonus_score(y, np.zeros_like(y))["total"] == pytest.approx(0)
    with pytest.raises(ValueError):
        bonus_score(y, y * np.nan)


@pytest.mark.parametrize("suffix", ["", ",rel_hepa", ",rel_mtubes,rel_tcell,rel_hepa"])
def test_csv_layouts(tmp_path, monkeypatch, suffix):
    source = tmp_path / "benchmark.csv"
    blanks = "," * suffix.count(",")
    source.write_text(f"guid,sequence{suffix}\n001,au{blanks}\nNA,GC{blanks}\n")
    output = tmp_path / "result.csv"
    model = specialist()
    mock = pd.DataFrame({"rel_hepa": [1.5, 0.5]})
    monkeypatch.setattr(model, "predict_sequences", lambda seqs: mock)
    assert predict(model, source, output) == 2
    assert output.read_text().splitlines() == ["guid,sequence,rel_hepa", "001,au,1.5", "NA,GC,0.5"]
    general = tmp_path / "main.csv"
    header = "guid,sequence,rel_mtubes,rel_tcell,rel_hepa\n"
    general.write_text(header + "001,au,1,2,3\nNA,GC,4,5,6\n")
    predict(model, source, output, general)
    assert output.read_text() == header + "001,au,1,2,1.5\nNA,GC,4,5,0.5\n"
    general.write_text(header + "001,GC,1,2,3\n")
    with pytest.raises(ValueError, match="keys"):
        predict(model, source, output, general)
    with pytest.raises(SystemExit):
        main(["predict", "--input", str(source), "--output", str(source)])


def test_invalid_output_keeps_previous_file(tmp_path, monkeypatch):
    model = specialist()
    source = tmp_path / "input.csv"
    source.write_text("guid,sequence\n01,AT\n")
    output = tmp_path / "output.csv"
    output.write_text("unchanged")
    monkeypatch.setattr(model, "predict_sequences", lambda _: pd.DataFrame({"rel_hepa": [0]}))
    with pytest.raises(ValueError, match="positive"):
        predict(model, source, output)
    assert output.read_text() == "unchanged"
