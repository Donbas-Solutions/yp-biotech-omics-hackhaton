#!/usr/bin/env python
"""Training entry point: fit on the organizer training table and save the model.

    python train.py [--train PATH_TO_TSV] [--seed 42] [--model-type {ensemble,base}]

The default is the ensemble (``models/ires_ensemble.joblib``); ``--model-type base`` trains the
kernel/pool model alone (``models/ires_screen.joblib``).

Equivalent to ``ires-screen train ...``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ires_screen.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
