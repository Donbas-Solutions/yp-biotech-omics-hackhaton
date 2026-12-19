from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ires_screen import cli
from ires_screen.cli import build_parser, main
from ires_screen.paths import default_model_path

HAS_RNA = importlib.util.find_spec("RNA") is not None
needs_rna = pytest.mark.skipif(not HAS_RNA, reason="the ensemble needs ViennaRNA")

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


def test_train_then_predict_writes_a_valid_submission(workdir, capsys, caplog):
    caplog.set_level(logging.INFO, logger="ires_screen.cli")
    common = [
        "--model-type",
        "base",
        "--config",
        str(workdir / "small.yaml"),
        "--train",
        str(workdir / "train.tsv"),
    ]
    model = workdir / "model.joblib"
    assert main(["train", *common, "--model", str(model)]) == 0
    assert model.exists()
    out = workdir / "submission.csv"
    assert (
        main(
            [
                "predict",
                "--model-type",
                "base",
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
    assert "format=2, seed=7, commit=" in caplog.text
    assert "Ignoring" not in caplog.text
    original = out.read_bytes()
    other = workdir / "other.yaml"
    other.write_text("seed: 42\n", encoding="utf-8")
    main(
        [
            "predict",
            "--model-type",
            "base",
            "--model",
            str(model),
            "--input",
            str(workdir / "input.csv"),
            "--output",
            str(out),
            "--config",
            str(other),
            "--seed",
            "43",
            "--train",
            str(workdir / "missing.tsv"),
        ]
    )
    for option in ("--seed=43", "saved seed=7", "--config=", "--train=", "--retrain"):
        assert option in caplog.text
    assert out.read_bytes() == original


@pytest.mark.parametrize("alias", ["same", "hardlink"])
def test_predict_protects_original_input(tmp_path, alias):
    source = tmp_path / "benchmark.csv"
    source.write_bytes(b"guid,sequence\na,text\n")
    dest = source
    if alias == "hardlink":
        dest = tmp_path / "alias.csv"
        dest.hardlink_to(source)
    with pytest.raises(SystemExit, match="overwrite --input"):
        main(["predict", "--input", str(source), "--output", str(dest)])
    assert source.read_bytes() == b"guid,sequence\na,text\n"


def test_bad_csv_fails_before_model_load_or_training(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("guid,sequence\nid,text,extra\n", encoding="utf-8")
    model = tmp_path / "cached.joblib"
    out = tmp_path / "out.csv"
    args = ["predict", "--input", str(source), "--output", str(out), "--model", str(model)]
    with pytest.raises(SystemExit, match="expected 2 fields"):
        main(args)
    assert not model.exists()
    model.write_bytes(b"invalid")
    with pytest.raises(SystemExit, match="expected 2 fields"):
        main(args)
    assert not out.exists()


def test_predict_trains_on_demand_when_no_model_exists(workdir):
    out = workdir / "submission.csv"
    model = workdir / "auto" / "model.joblib"
    rc = main(
        [
            "predict",
            "--model-type",
            "base",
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


def test_evaluate_writes_metrics_json(workdir, capsys, monkeypatch):
    monkeypatch.setattr("ires_screen.pipeline.git_commit", lambda: "abc1234")
    report = workdir / "cv.json"
    rc = main(
        [
            "evaluate",
            "--model-type",
            "base",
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
    assert {"all_raw_leaflet_rhi", data["primary_report"]} <= set(data["reports"])
    assert data["split_seed"] == 42 and len(data["split_sha256"]) == 64
    assert data["aggregation"] == "pooled_oof"
    assert data["thresholds"]["r_hi"]["hepa"] == 0.3858
    assert data["seed"] == 7 and data["protocol"] == "nested_cluster_v2"
    assert len(data["folds"]) == 3
    assert sum(f["n_test"] for f in data["folds"]) == 200
    for fold in data["folds"]:
        scores = fold["scores"]
        assert set(scores["cells"]) == {"mtubes", "tcell", "hepa"}
        for name in ("s2", "s3"):
            assert sum(c[name] for c in scores["cells"].values()) == pytest.approx(
                scores[name.upper()]
            )
    assert all(f["calibrator"]["slope"] > 0 for f in data["folds"])
    totals = pd.Series(f["scores"]["total"] for f in data["folds"])
    assert data["fold_summary"]["mean"] == pytest.approx(totals.mean())
    assert data["fold_summary"]["sd_over_folds"] == pytest.approx(totals.std())
    assert data["git_commit"] == "abc1234"
    assert datetime.fromisoformat(data["started_at"]).tzinfo is not None
    assert data["input_sha256"] == hashlib.sha256((workdir / "train.tsv").read_bytes()).hexdigest()
    assert data["primary_report"] == "all_calibrated_leaflet_rhi"
    assert set(data["experimental_reports"]) == data["reports"].keys() - {data["primary_report"]}
    assert "inside its outer training split only" in data["note"]
    output = capsys.readouterr().out
    assert output.index("Primary CV") < output.index("Experimental CV")


def test_missing_training_table_is_a_clear_error(workdir):
    with pytest.raises(SystemExit, match="training table not found"):
        main(
            [
                "train",
                "--model-type",
                "base",
                "--train",
                str(workdir / "nope.tsv"),
                "--model",
                str(workdir / "m.joblib"),
            ]
        )


def test_seed_flag_overrides_config(workdir):
    report = workdir / "cv.json"
    main(
        [
            "evaluate",
            "--model-type",
            "base",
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


@pytest.mark.parametrize(
    "kind", ["base", pytest.param("ensemble", marks=[needs_rna, pytest.mark.slow])]
)
def test_submission_rehearsal(workdir, record_property, kind):
    """Use real entry points from a clean directory, with synthetic data only."""
    root = Path(__file__).resolve().parents[1]
    benchmark = workdir / "input.csv"
    training = pd.read_csv(workdir / "train.tsv", sep="\t")
    incoming = pd.read_csv(benchmark, dtype=str)
    assert set(training.guid).isdisjoint(incoming.guid)
    incoming.loc[:1, "guid"] = ["00012", "NA"]
    for col in ("rel_mtubes", "rel_tcell", "rel_hepa"):
        incoming[col] = ""
    incoming.to_csv(benchmark, index=False)
    original = benchmark.read_bytes()
    model = workdir / "local.joblib"
    output = workdir / "submission.csv"

    def run(script, *args):
        return subprocess.run(
            [sys.executable, str(root / script), *args],
            cwd=workdir,
            check=True,
            capture_output=True,
        )

    checker = "scripts/check_submission.py"
    run(checker, "--input-only", benchmark)
    t0 = time.perf_counter()
    run(
        "train.py",
        "--model-type",
        kind,
        "--config",
        "small.yaml",
        "--train",
        "train.tsv",
        "--model",
        model,
    )
    t1 = time.perf_counter()
    # Missing training path makes unexpected automatic retraining a test failure.
    run(
        "predict.py",
        "--model-type",
        kind,
        "--model",
        model,
        "--train",
        "absent.tsv",
        "--input",
        benchmark,
        "--output",
        output,
    )
    t2 = time.perf_counter()
    run(checker, output, "--reference", benchmark)
    assert original == benchmark.read_bytes()
    assert len(pd.read_csv(output)) == len(incoming)
    record_property("train_seconds", round(t1 - t0, 2))
    record_property("predict_seconds", round(t2 - t1, 2))


def test_the_ensemble_is_the_default_model_type():
    parser = build_parser()
    for command in ("train", "predict"):
        extra = ["--input", "i.csv", "--output", "o.csv"] if command == "predict" else []
        assert parser.parse_args([command, *extra]).model_type == "ensemble"
        assert parser.parse_args([command, *extra, "--model-type", "base"]).model_type == "base"
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--model-type", "nonsense"])


def test_each_model_type_has_its_own_default_file():
    base, ensemble = default_model_path("base"), default_model_path("ensemble")
    assert base.name == "ires_screen.joblib" and ensemble.name == "ires_ensemble.joblib"
    assert base.parent == ensemble.parent
    assert default_model_path() == base
    with pytest.raises(ValueError, match="unknown model kind"):
        default_model_path("other")


def test_ensemble_without_viennarna_fails_before_any_work(workdir, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    model = workdir / "ens.joblib"
    with pytest.raises(SystemExit, match=r"(?s)ViennaRNA.*--model-type base"):
        main(["train", "--train", str(workdir / "train.tsv"), "--model", str(model)])
    assert not model.exists()
    out = workdir / "submission.csv"
    with pytest.raises(SystemExit, match="ViennaRNA"):
        main(
            [
                "predict",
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
    assert not out.exists() and not model.exists()


def test_ensemble_module_is_an_alias_of_the_shared_cli(monkeypatch):
    from ires_screen import ensemble

    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(list(argv)) or 0)
    assert ensemble.main(["train", "--model", "m.joblib"]) == 0
    assert seen == [["train", "--model-type", "ensemble", "--model", "m.joblib"]]
    with pytest.raises(SystemExit, match="usage"):
        ensemble.main(["evaluate"])


@needs_rna
def test_wrong_model_type_for_a_saved_model_is_a_clear_error(workdir):
    base_model = workdir / "base.joblib"
    common = ["--config", str(workdir / "small.yaml"), "--train", str(workdir / "train.tsv")]
    assert main(["train", "--model-type", "base", *common, "--model", str(base_model)]) == 0
    with pytest.raises(SystemExit, match="--model-type"):
        main(
            [
                "predict",
                "--model-type",
                "ensemble",
                "--model",
                str(base_model),
                "--input",
                str(workdir / "input.csv"),
                "--output",
                str(workdir / "out.csv"),
            ]
        )


@needs_rna
@pytest.mark.slow
def test_evaluate_ensemble_writes_its_own_report(workdir, monkeypatch):
    monkeypatch.setattr("ires_screen.pipeline.git_commit", lambda: "abc1234")
    report = workdir / "cv_ensemble.json"
    rc = main(
        [
            "evaluate",
            "--config",
            str(workdir / "small.yaml"),
            "--train",
            str(workdir / "train.tsv"),
            "--cache",
            str(workdir / "feature_cache"),
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["model_type"] == "ensemble"
    assert data["split_seed"] == 42 and data["protocol"] == "nested_cluster_v2"
    assert len(data["folds"]) == 3
    assert {"centre", "beta"} <= set(data["folds"][0]["calibrator"])
    assert "blend_single_calibrator_leaflet_rhi" in data["reports"]


def test_evaluate_saves_held_out_predictions_in_the_check_cv_format(workdir, monkeypatch):
    from ires_screen.data import read_train
    from ires_screen.evaluation import evaluation_split

    monkeypatch.setattr("ires_screen.pipeline.git_commit", lambda: "abc1234")
    oof_path = workdir / "oof.csv"
    rc = main(
        [
            "evaluate",
            "--model-type",
            "base",
            "--config",
            str(workdir / "small.yaml"),
            "--train",
            str(workdir / "train.tsv"),
            "--report",
            str(workdir / "cv.json"),
            "--save-oof",
            str(oof_path),
        ]
    )
    assert rc == 0
    frame = pd.read_csv(oof_path, keep_default_na=False, dtype={"guid": str})
    split = evaluation_split(read_train(workdir / "train.tsv"), 3)
    assert split.align_predictions(frame).shape == (len(frame), 3)
    assert np.isfinite(frame.filter(like="log2_").to_numpy()).all()


def test_evaluate_refuses_to_overwrite_the_training_table_with_predictions(workdir):
    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        main(
            [
                "evaluate",
                "--model-type",
                "base",
                "--config",
                str(workdir / "small.yaml"),
                "--train",
                str(workdir / "train.tsv"),
                "--report",
                str(workdir / "cv.json"),
                "--save-oof",
                str(workdir / "train.tsv"),
            ]
        )
