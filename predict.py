#!/usr/bin/env python
"""Inference entry point: fill a submission-format CSV (guid, sequence) with predictions.

    python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv

Uses ``models/ires_screen.joblib`` when present; otherwise trains from the training table first
(see README: data location, ``IRES_TRAIN_PATH``). Equivalent to ``ires-screen predict ...``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ires_screen.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
