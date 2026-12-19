"""Small shared helpers: seeding, logging, environment metadata."""

from __future__ import annotations

import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed every RNG we may touch. Estimators additionally receive ``random_state`` explicitly."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (legacy global seed for third-party code paths)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional (language-model experiments on Colab)
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def configure_logging(verbosity: int = 0) -> None:
    level = (
        logging.WARNING if verbosity < 0 else (logging.INFO if verbosity == 0 else logging.DEBUG)
    )
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def package_versions() -> dict[str, str]:
    """Versions of the libraries that can change numerical results (stored with every model)."""
    import joblib
    import pandas
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def git_commit(root: Path | None = None) -> str | None:
    """Short git hash of the working tree (None when not in a repository / git unavailable)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root or Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None
