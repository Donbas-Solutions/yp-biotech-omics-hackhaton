from __future__ import annotations

from pathlib import Path

import pytest

from ires_screen.config import Config, load_config

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_yaml_mirrors_dataclass_defaults():
    assert Config.from_yaml(DEFAULT_YAML) == Config()


def test_partial_yaml_overrides_nested_values(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "seed: 5\nkernel:\n  k: 4\ncalibration:\n  slope_grid: [0.5, 1.0]\n", encoding="utf-8"
    )
    cfg = load_config(path)
    assert cfg.seed == 5
    assert cfg.kernel.k == 4 and cfg.kernel.lam == Config().kernel.lam
    assert cfg.calibration.slope_grid == (0.5, 1.0)


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("kernel:\n  kk: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_config(path)


def test_config_roundtrips_through_dict():
    cfg = Config.from_dict(Config().to_dict())
    assert cfg == Config()


def test_none_path_gives_defaults():
    assert load_config(None) == Config()
