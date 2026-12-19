"""Paths and names of the tree-head package.

Task constants (cell types, column names, leaflet thresholds, seed, output clip) are defined once,
in ``ires_screen.constants``, and re-exported here under the names this package uses.
"""
from __future__ import annotations

from pathlib import Path

from ires_screen.constants import (
    CELL_PAIRS,
    CELL_TYPES,
    DEFAULT_SEED,
    KAPPA,
    LOG2_CLIP,
    LOG2_COLS,
    R_HI,
    R_LO,
    REL_COLS,
    SUBMISSION_COLS,
)

SEED = DEFAULT_SEED

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
TRAIN_TSV = DATA_DIR / "WinOmicsHack_YP_IRES_train.tsv"

CELLS = CELL_TYPES
LOG_COLS = LOG2_COLS
PAIRS = tuple((CELL_TYPES[i], CELL_TYPES[j]) for i, j in CELL_PAIRS)

__all__ = [
    "CELLS",
    "DATA_DIR",
    "KAPPA",
    "LOG2_CLIP",
    "LOG_COLS",
    "MODEL_DIR",
    "OUT_DIR",
    "PAIRS",
    "REL_COLS",
    "ROOT",
    "R_HI",
    "R_LO",
    "SEED",
    "SUBMISSION_COLS",
    "TRAIN_TSV",
]
