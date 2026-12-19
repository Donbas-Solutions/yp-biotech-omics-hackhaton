#!/usr/bin/env python
"""Training entry point: fit on the organizer training table and save ``models/ires_screen.joblib``.

    python train.py [--train PATH_TO_TSV] [--seed 42]

Equivalent to ``ires-screen train ...``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ires_screen.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
