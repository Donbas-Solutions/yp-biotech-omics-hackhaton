from __future__ import annotations

import json

import pandas as pd
import pytest

from ires_screen.cli import main

SMALL_YAML = """\
seed: 7
cv: {n_splits: 3, inner_splits: 3}
kernel: {k: 4}
pools: {max_iter: 30}
stack: {max_iter: 40, learning_rate: 0.1, min_samples_leaf: 5}
"""


@pytest.fixture
def workdir(tmp_path, synthetic_df):
    train = synthetic_df.iloc[:200]
    train.to_csv(tmp_path / "train.tsv", sep="\t", index=False)
    synthetic_df.iloc[200:][["guid", "sequence"]].to_csv(tmp_path / "input.csv", index=False)
    (tmp_path / "small.yaml").write_text(SMALL_YAML, encoding="utf-8")
    return tmp_path


def test_train_then_predict_writes_a_valid_submission(workdir, capsys):
    common = ["--config", str(workdir / "small.yaml"), "--train", str(workdir / "train.tsv")]
    model = workdir / "model.joblib"
    assert main(["train", *common, "--model", str(model)]) == 0
    assert model.exists()
    out = workdir / "submission.csv"
    assert (
        main(
            [
                "predict",
                "--model",
                str(model),
                "--input",
                str(workdir / "input.csv"),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    sub = pd.read_csv(out)
    assert list(sub.columns) == ["guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"]
    assert len(sub) == 40 and (sub.iloc[:, 2:] > 0).all().all()
    assert "wrote 40 predictions" in capsys.readouterr().out


def test_predict_trains_on_demand_when_no_model_exists(workdir):
    out = workdir / "submission.csv"
    model = workdir / "auto" / "model.joblib"
    rc = main(
        [
            "predict",
            "--config",
            str(workdir / "small.yaml"),
            "--train",
            str(workdir / "train.tsv"),
            "--model",
            str(model),
            "--input",
            str(workdir / "input.csv"),
            "--output",
            str(out),
        ]
    )
    assert rc == 0 and out.exists() and model.exists()


def test_evaluate_writes_metrics_json(workdir):
    report = workdir / "cv.json"
    rc = main(
        [
            "evaluate",
            "--config",
            str(workdir / "small.yaml"),
            "--train",
            str(workdir / "train.tsv"),
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert {"all_raw", "all_calibrated"} <= set(data["reports"])
    assert data["seed"] == 7 and data["calibrator"]["slope"] > 0


def test_missing_training_table_is_a_clear_error(workdir):
    with pytest.raises(SystemExit, match="training table not found"):
        main(["train", "--train", str(workdir / "nope.tsv"), "--model", str(workdir / "m.joblib")])


def test_seed_flag_overrides_config(workdir):
    report = workdir / "cv.json"
    main(
        [
            "evaluate",
            "--config",
            str(workdir / "small.yaml"),
            "--train",
            str(workdir / "train.tsv"),
            "--seed",
            "11",
            "--report",
            str(report),
        ]
    )
    assert json.loads(report.read_text(encoding="utf-8"))["seed"] == 11
