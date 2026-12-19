"""Central configuration: seed, paths, cell types, scoring constants.

Scoring constants are copied from ``Submission/scoring_leaflet.pdf`` and defined only here.
"""
from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
TRAIN_TSV = DATA_DIR / "WinOmicsHack_YP_IRES_train.tsv"

CELLS = ("mtubes", "tcell", "hepa")
REL_COLS = tuple(f"rel_{c}" for c in CELLS)
LOG_COLS = tuple(f"log2_{c}" for c in CELLS)
SUBMISSION_COLS = ("guid", "sequence") + REL_COLS

# --- scoring leaflet constants -------------------------------------------------------
R_LO = 0.1247
R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
KAPPA = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}
WEIGHTS = {"auprc": 7.0, "rank": 6.0, "mag": 5.0, "delta": 21.0}
PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

# Predictions are clipped to this log2 range before exponentiation (finite, > 0 guaranteed).
LOG2_CLIP = (-12.0, 8.0)
