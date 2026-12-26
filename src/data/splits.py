"""Leakage-free cell-grouped splits and exact Severson (2019) benchmark partitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assert_no_cell_leakage(
    train_ids: list[str] | set[str],
    val_or_test_ids: list[str] | set[str],
    label: str = "split",
) -> None:
    """Raise AssertionError if any cell_id appears in both partitions."""
    overlap = set(train_ids) & set(val_or_test_ids)
    if overlap:
        raise AssertionError(
            f"DATA LEAKAGE detected in {label}: {len(overlap)} overlapping cells "
            f"(sample: {sorted(overlap)[:5]})"
        )


def build_severson_splits(cells_df: pd.DataFrame) -> dict[str, list[str]]:
    """Return the project batch holdout using the cleaned MATR dataset.

    Train: batch1 (41 cells), Primary Test: batch2 (43 cells), Secondary Test: batch3 (40 cells).
    """
    matr = cells_df.loc[cells_df["dataset"] == "MATR"].copy()
    if matr.empty:
        raise ValueError("No MATR rows found in cells_df")

    splits = {
        "train": sorted(matr.loc[matr["batch"] == "batch1", "cell_id"].tolist()),
        "primary_test": sorted(matr.loc[matr["batch"] == "batch2", "cell_id"].tolist()),
        "secondary_test": sorted(matr.loc[matr["batch"] == "batch3", "cell_id"].tolist()),
    }
    assert_no_cell_leakage(splits["train"], splits["primary_test"], "severson train/primary")
    assert_no_cell_leakage(splits["train"], splits["secondary_test"], "severson train/secondary")
    assert_no_cell_leakage(
        splits["primary_test"], splits["secondary_test"], "severson primary/secondary"
    )
    return splits


def published_split(cells):
    """Apply alternating zero-based indices to the cleaned, ordered 84-cell pool."""
    batches = build_severson_splits(cells)
    joined = batches["train"] + batches["primary_test"]
    if len(joined) != 84 or len(batches["secondary_test"]) != 40:
        raise ValueError("Published split requires the complete curated cohort")
    return {
        "train": joined[1:83:2],
        "primary_test": joined[:83:2] + [joined[83]],
        "secondary_test": batches["secondary_test"],
    }


def build_stratified_group_kfold(
    cells_df: pd.DataFrame,
    n_splits: int = 5,
    n_bins: int = 5,
    seed: int = 42,
    dataset_filter: str | None = None,
) -> list[dict[str, list[str]]]:
    """Create reproducible cell-grouped folds stratified by cycle-life quantiles."""
    df = cells_df.copy()
    if dataset_filter is not None:
        df = df.loc[df["dataset"] == dataset_filter].copy()
    if len(df) < n_splits:
        raise ValueError(f"Need at least {n_splits} cells, got {len(df)}")

    df = df.sort_values("cell_id").reset_index(drop=True)
    log_life = np.log10(np.maximum(df["cycle_life"].to_numpy(dtype=np.float64), 1.0))
    effective_bins = max(2, min(n_bins, len(df) // n_splits))
    y_bins = pd.qcut(log_life, q=effective_bins, labels=False, duplicates="drop")
    groups = df["cell_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[dict[str, list[str]]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(df, y_bins, groups)):
        train_ids = sorted(groups[tr_idx].tolist())
        val_ids = sorted(groups[va_idx].tolist())
        assert_no_cell_leakage(train_ids, val_ids, f"cv_fold_{fold_idx}")
        folds.append({"fold": fold_idx, "train": train_ids, "val": val_ids})
    return folds


def build_lodo_splits(cells_df: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """Leave-One-Dataset-Out splits for cross-lab and cross-chemistry evaluation."""
    datasets = sorted(cells_df["dataset"].unique().tolist())
    splits: dict[str, dict[str, list[str]]] = {}
    for target_ds in datasets:
        train_ids = sorted(cells_df.loc[cells_df["dataset"] != target_ds, "cell_id"].tolist())
        test_ids = sorted(cells_df.loc[cells_df["dataset"] == target_ds, "cell_id"].tolist())
        assert_no_cell_leakage(train_ids, test_ids, f"lodo_{target_ds}")
        splits[target_ds] = {"train": train_ids, "test": test_ids}
    return splits


def save_splits(splits: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(splits, fh, indent=2)


def load_splits(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
