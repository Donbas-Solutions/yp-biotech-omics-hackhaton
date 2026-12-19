"""The tree-head package shares the project's constants and its scorer (no second copy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ires_screen import constants
from ires_screen.scoring import score as official_score
from irespred import config as tree_config
from irespred.scoring import score as tree_score
from irespred.scoring import training_kappa

CELLS = constants.CELL_TYPES


def _data(n: int = 300, seed: int = 0, nan_hepa: float = 0.15):
    rng = np.random.default_rng(seed)
    Y = np.where(
        rng.random((n, 3)) < 0.4, rng.uniform(0.1, 2.4, (n, 3)), rng.uniform(-4, -0.1, (n, 3))
    )
    Y[rng.random(n) < nan_hepa, 2] = np.nan
    P = np.nan_to_num(Y, nan=0.0) + rng.normal(0, 1.0, Y.shape)
    return Y, P


def _as_dict(M):
    return {c: M[:, j] for j, c in enumerate(CELLS)}


def test_constants_are_the_shared_objects():
    assert tree_config.R_HI is constants.R_HI
    assert tree_config.KAPPA is constants.KAPPA
    assert tree_config.R_LO == constants.R_LO
    assert tree_config.SEED == constants.DEFAULT_SEED
    assert tree_config.CELLS == constants.CELL_TYPES
    assert tree_config.LOG_COLS == constants.LOG2_COLS
    assert tree_config.REL_COLS == constants.REL_COLS
    assert tree_config.SUBMISSION_COLS == constants.SUBMISSION_COLS
    assert tree_config.LOG2_CLIP == constants.LOG2_CLIP


def test_no_second_copy_of_the_leaflet_numbers():
    literals = ("0.4911", "0.6976", "0.3858", "0.8518", "1.0658", "0.6422", "0.1247")
    for path in Path(tree_config.__file__).parent.glob("*.py"):
        text = path.read_text()
        for literal in literals:
            assert literal not in text, f"{literal} is hard-coded in {path.name}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adapter_matches_the_official_scorer(seed):
    Y, P = _data(seed=seed)
    ours = tree_score(_as_dict(Y), _as_dict(P))
    ref = official_score(Y, P)
    assert ours["total"] == pytest.approx(ref.total, abs=1e-12)
    for key, value in (("S1", ref.s1), ("S2", ref.s2), ("S3", ref.s3), ("S4", ref.s4)):
        assert ours[key] == pytest.approx(value, abs=1e-12)
    for c in CELLS:
        assert ours[f"auprc_{c}"] == pytest.approx(ref.cells[c].auprc)
        assert ours[f"rho_{c}"] == pytest.approx(ref.cells[c].rho_active)
        assert ours[f"rhi_{c}"] == constants.R_HI[c]


def test_recomputed_rhi_is_the_constant_predictor_on_the_evaluated_actives():
    Y, P = _data(seed=3)
    out = tree_score(_as_dict(Y), _as_dict(P), recompute_rhi=True)
    for j, c in enumerate(CELLS):
        act = Y[np.isfinite(Y[:, j]) & (Y[:, j] > 0), j]
        assert out[f"rhi_{c}"] == pytest.approx(np.sqrt(np.mean((constants.KAPPA[c] - act) ** 2)))
    # a predictor equal to the constant kappa scores zero in the magnitude block
    const = {c: np.full(len(Y), constants.KAPPA[c]) for c in CELLS}
    assert tree_score(_as_dict(Y), const, recompute_rhi=True)["S3"] == pytest.approx(0.0, abs=1e-9)


def test_training_kappa_is_the_mean_log2_of_the_actives(synthetic_df):
    kappa = training_kappa(synthetic_df)
    for c in CELLS:
        col = synthetic_df[f"log2_{c}"]
        assert kappa[c] == pytest.approx(col[col > 0].mean())
