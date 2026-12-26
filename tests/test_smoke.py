"""Smoke tests verifying config integrity, CPU-only policy, and package imports."""

from __future__ import annotations

import src
from src.config import REPO_ROOT, load_config, resolve_path


def test_package_version() -> None:
    assert src.__version__ == "0.1.0"


def test_config_loads_and_disables_local_gpu() -> None:
    cfg = load_config()
    assert cfg["project"]["use_local_gpu"] is False
    assert cfg["task"]["eol_soh_threshold"] == 0.80
    assert cfg["task"]["primary_cutoff_k"] == 100
    assert cfg["cv"]["group_col"] == "cell_id"
    assert resolve_path(cfg["paths"]["data_raw"]).parent == REPO_ROOT / "data"


def test_dataset_definitions_complete() -> None:
    cfg = load_config()
    ds = cfg["datasets"]
    assert {"matr", "clo", "hust", "crush"}.issubset(ds.keys())
    total_matr = sum(b["expected_cells"] for b in ds["matr"]["batches"].values())
    assert total_matr == 124
    assert ds["hust"]["expected_cells"] == 77
