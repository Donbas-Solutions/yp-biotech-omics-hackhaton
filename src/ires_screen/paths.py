"""Path resolution that works from any working directory."""

from __future__ import annotations

import os
from pathlib import Path

#: Repository root when running from a source checkout (src/ires_screen/paths.py -> repo).
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

TRAIN_ENV_VAR = "IRES_TRAIN_PATH"
DEFAULT_TRAIN_PATH = "data/raw/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv"
#: The two trainable models: the kernel/pool stack alone, and its blend with the tree and
#: LightGBM heads.
MODEL_KINDS: tuple[str, ...] = ("ensemble", "base")
DEFAULT_MODEL_KIND = "ensemble"
DEFAULT_MODEL_RELPATHS: dict[str, Path] = {
    "base": Path("models") / "ires_screen.joblib",
    "ensemble": Path("models") / "ires_ensemble.joblib",
}
DEFAULT_MODEL_RELPATH = DEFAULT_MODEL_RELPATHS["base"]


def resolve_input(path: str | Path) -> Path:
    """Locate an *existing* input: absolute path, else relative to CWD, else to the repo root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    for base in (Path.cwd(), REPO_ROOT):
        if (base / p).exists():
            return base / p
    return Path.cwd() / p  # let the caller raise a clear FileNotFoundError for this path


def train_path(cli_value: str | Path | None, config_value: str | Path = DEFAULT_TRAIN_PATH) -> Path:
    """Training table location: CLI flag > $IRES_TRAIN_PATH > config file."""
    if cli_value is not None:
        return resolve_input(cli_value)
    env = os.environ.get(TRAIN_ENV_VAR)
    return resolve_input(env if env else config_value)


def default_model_path(kind: str = "base") -> Path:
    """``<repo>/models/<file>.joblib`` of this model kind (same for train and predict)."""
    if kind not in DEFAULT_MODEL_RELPATHS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}")
    base = REPO_ROOT if (REPO_ROOT / "pyproject.toml").exists() else Path.cwd()
    return base / DEFAULT_MODEL_RELPATHS[kind]
