"""Single source of truth for task constants (scoring leaflet, column names, seeds)."""

from __future__ import annotations

import math

CELL_TYPES: tuple[str, ...] = ("mtubes", "tcell", "hepa")
LOG2_COLS: tuple[str, ...] = tuple(f"log2_{c}" for c in CELL_TYPES)
REL_COLS: tuple[str, ...] = tuple(f"rel_{c}" for c in CELL_TYPES)
SUBMISSION_COLS: tuple[str, ...] = ("guid", "sequence", *REL_COLS)

#: Cell-type pairs (indices into CELL_TYPES) used by the cell-type discrimination block (S4).
CELL_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))

#: Assay floor, from the scoring leaflet: 15 % RSD over n=3 replicates as a log2 standard deviation.
R_LO: float = math.sqrt(math.log(1.0 + (0.15 / math.sqrt(3.0)) ** 2)) / math.log(2.0)

#: Log2-RMSE of the constant predictor on the *benchmark* actives (scoring leaflet).
R_HI: dict[str, float] = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}

#: Mean log2 activity of the training actives (scoring leaflet; recomputable from the train set).
KAPPA: dict[str, float] = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}

#: Random seed used everywhere unless the config says otherwise.
DEFAULT_SEED: int = 42

#: Safety clip for submitted log2 values so the ratios stay finite and strictly positive.
LOG2_CLIP: tuple[float, float] = (-20.0, 10.0)
