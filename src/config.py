"""Configuration loader for CycleSight Battery Early-Cycle RUL Predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "experiment.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML experiment configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}")
    return cfg


def resolve_path(relative_or_abs: str | Path, root: Path = REPO_ROOT) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (root / p)
