"""Models share one outer partition and one pooled score."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ires_screen.constants import LOG2_COLS
from ires_screen.data import log2_targets
from ires_screen.evaluation import PRIMARY_REPORT, evaluation_split, score_oof
from ires_screen.scoring import score


def test_external_rehearsal(synthetic_df, tmp_path):
    df = synthetic_df.copy()
    df.loc[:1, "guid"] = ["NA", "00012"]
    path = tmp_path / "train.tsv"
    df.to_csv(path, sep="\t", index=False)
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_cv.py"
    command = [sys.executable, script, "--train", path]
    manifest = tmp_path / "ids.csv"
    out = subprocess.check_output([*command, "--export-folds", manifest])
    expected = evaluation_split(df)
    assert json.loads(out)["split_sha256"] == expected.fingerprint
    table = pd.read_csv(manifest, keep_default_na=False, dtype={"guid": str})
    pd.testing.assert_frame_equal(table, expected.manifest, check_dtype=False)
    truth = log2_targets(df)
    pred = np.random.default_rng(5).normal(size=truth.shape)
    table[list(LOG2_COLS)] = pred
    path = tmp_path / "pred.csv"
    table.iloc[::-1].to_csv(path, index=False)
    result = json.loads(subprocess.check_output([*command, "--oof", path]))
    assert result["reports"][PRIMARY_REPORT]["total"] == pytest.approx(score(truth, pred).total)
    assert result["split_sha256"] == expected.fingerprint


def test_reject_wrong_folds_and_incomplete_predictions(synthetic_df):
    split = evaluation_split(synthetic_df)
    frame = split.manifest.copy()
    frame[list(LOG2_COLS)] = log2_targets(synthetic_df)
    with pytest.raises(ValueError, match="identifiers"):
        split.align_predictions(frame.iloc[1:])
    with pytest.raises(
        ValueError,
        match="duplicate",
    ):
        split.align_predictions(pd.concat([frame, frame.iloc[:1]]))
    frame.loc[0, "fold"] = 99
    with pytest.raises(ValueError, match="fold assignments"):
        split.align_predictions(frame)


def test_reject_nonfinite_prediction():
    with pytest.raises(ValueError, match="finite"):
        score_oof(np.ones((10, 3)), np.full((10, 3), np.nan))


def test_split_identity_tracks_membership(synthetic_df):
    original = evaluation_split(synthetic_df)
    assert evaluation_split(synthetic_df.copy()).fingerprint == original.fingerprint
    assert evaluation_split(synthetic_df, 4).fingerprint != original.fingerprint
    assert original.metadata()["split_seed"] == 42
    assert original.manifest.fold.value_counts().sum() == len(synthetic_df)
    broken = synthetic_df.copy()
    broken.loc[0, "guid"] = broken.loc[1, "guid"]
    with pytest.raises(ValueError, match="unique guid"):
        evaluation_split(broken)
