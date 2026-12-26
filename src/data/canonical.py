"""Canonical per-cell schema and validation utilities shared across all datasets.

Every raw loader (MATR, CLO, HUST, CALCE, RWTH, SNL, HNEI, UL_PUR) normalizes data into:
  1. Cell summary table (Parquet): one row per cell (cell_id, dataset, chemistry, split_tag,
     cycle_life, nominal_capacity_ah, knee_cycle, qc_status, ...)
  2. Cycle summary table (Parquet): one row per (cell_id, cycle_index) (q_discharge_ah,
     q_charge_ah, ir_ohm, t_avg_c, t_min_c, t_max_c, charge_time_s, soh, ...)
  3. Curve tensor archive (NPZ): resampled fixed-grid Q_d(V), T_d(V), I_d(V), and
     chemistry-normalized voltage-window curves for early cycles (c <= max_k).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CELL_REQUIRED_COLS = (
    "cell_id",
    "dataset",
    "chemistry",
    "nominal_capacity_ah",
    "cycle_life",
    "n_cycles_recorded",
    "batch",
    "qc_flag",
)

CYCLE_REQUIRED_COLS = (
    "cell_id",
    "dataset",
    "cycle_index",
    "q_discharge_ah",
    "q_charge_ah",
    "soh",
    "ir_ohm",
    "t_avg_c",
    "t_min_c",
    "t_max_c",
    "charge_time_s",
)


@dataclass
class CanonicalCell:
    """In-memory representation of a single standardized battery cell."""

    cell_id: str
    dataset: str
    chemistry: str
    batch: str
    nominal_capacity_ah: float
    cycle_life: int
    protocol: str = "unknown"
    ambient_temp_c: float = float("nan")
    qc_flag: str = "ok"
    notes: str = ""
    # Cycle-level 1D arrays of equal length N_cycles
    cycle_index: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))
    q_discharge_ah: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    q_charge_ah: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    ir_ohm: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    t_avg_c: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    t_min_c: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    t_max_c: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    charge_time_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    # Fixed-grid early-cycle curves: shape (n_early, n_grid)
    q_d_grid: np.ndarray | None = None  # Discharge Q(V) on native chemistry grid
    t_d_grid: np.ndarray | None = None  # Discharge T(V) on native chemistry grid
    q_d_norm_grid: np.ndarray | None = None  # Discharge Q on normalized [0,1] voltage grid

    def to_cell_row(self, knee_cycle: float = float("nan")) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "dataset": self.dataset,
            "chemistry": self.chemistry,
            "batch": self.batch,
            "protocol": self.protocol,
            "ambient_temp_c": float(self.ambient_temp_c),
            "nominal_capacity_ah": float(self.nominal_capacity_ah),
            "cycle_life": int(self.cycle_life),
            "n_cycles_recorded": int(len(self.cycle_index)),
            "knee_cycle": float(knee_cycle),
            "qc_flag": self.qc_flag,
            "notes": self.notes,
        }

    def to_cycle_frame(self) -> pd.DataFrame:
        n = len(self.cycle_index)
        if n == 0:
            raise ValueError(f"Cell {self.cell_id} has zero cycles")
        soh = self.q_discharge_ah.astype(np.float32) / float(self.nominal_capacity_ah)
        return pd.DataFrame(
            {
                "cell_id": [self.cell_id] * n,
                "dataset": [self.dataset] * n,
                "cycle_index": self.cycle_index.astype(np.int32),
                "q_discharge_ah": self.q_discharge_ah.astype(np.float32),
                "q_charge_ah": _pad_or_trim(self.q_charge_ah, n),
                "soh": soh,
                "ir_ohm": _pad_or_trim(self.ir_ohm, n),
                "t_avg_c": _pad_or_trim(self.t_avg_c, n),
                "t_min_c": _pad_or_trim(self.t_min_c, n),
                "t_max_c": _pad_or_trim(self.t_max_c, n),
                "charge_time_s": _pad_or_trim(self.charge_time_s, n),
            }
        )


def _pad_or_trim(arr: np.ndarray, n: int) -> np.ndarray:
    if arr is None or len(arr) == 0:
        return np.full(n, np.nan, dtype=np.float32)
    out = np.asarray(arr, dtype=np.float32)
    if len(out) == n:
        return out
    if len(out) > n:
        return out[:n]
    padded = np.full(n, np.nan, dtype=np.float32)
    padded[: len(out)] = out
    return padded


def compute_eol_cycle(
    q_discharge_ah: np.ndarray,
    nominal_capacity_ah: float,
    threshold: float = 0.80,
    min_valid_cycle: int = 5,
    consecutive: int = 2,
) -> int:
    """Estimate EOL cycle index (1-indexed) where capacity drops below threshold * nominal.

    Requires `consecutive` consecutive cycles below the threshold to ignore single-cycle
    measurement spikes. Returns total recorded cycles if EOL is never reached.
    """
    q = np.asarray(q_discharge_ah, dtype=np.float64)
    eol_cap = nominal_capacity_ah * threshold
    below = (np.isfinite(q)) & (q <= eol_cap)
    below[: min(min_valid_cycle, len(below))] = False
    if len(below) == 0:
        return 0
    streak = 0
    for idx, flag in enumerate(below):
        if flag:
            streak += 1
            if streak >= consecutive:
                return int(idx - consecutive + 2)  # 1-indexed first cycle in streak
        else:
            streak = 0
    return int(len(q))


def resample_discharge_curve(
    voltage: np.ndarray,
    capacity: np.ndarray,
    v_grid: np.ndarray,
    temperature: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Interpolate a single cycle's discharge Q(V) (and optional T(V)) onto a fixed grid.

    Handles non-monotonic voltage noise safely by sorting ascending and averaging duplicate
    voltages before linear interpolation with boundary NaN masking (no wild extrapolation).
    """
    v = np.asarray(voltage, dtype=np.float64).ravel()
    q = np.asarray(capacity, dtype=np.float64).ravel()
    mask = np.isfinite(v) & np.isfinite(q)
    if mask.sum() < 10:
        t_out = np.full(len(v_grid), np.nan, dtype=np.float32) if temperature is not None else None
        return np.full(len(v_grid), np.nan, dtype=np.float32), t_out

    v = v[mask]
    q = q[mask]
    t = (
        np.asarray(temperature, dtype=np.float64).ravel()[mask]
        if temperature is not None and len(temperature) == len(mask)
        else None
    )

    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q[order]

    # Deduplicate voltage points using mean aggregation
    v_uniq, inv = np.unique(v_sorted, return_inverse=True)
    if len(v_uniq) < 10:
        t_out = np.full(len(v_grid), np.nan, dtype=np.float32) if temperature is not None else None
        return np.full(len(v_grid), np.nan, dtype=np.float32), t_out

    counts = np.bincount(inv).astype(np.float64)
    q_uniq = np.bincount(inv, weights=q_sorted) / counts
    q_interp = np.interp(v_grid, v_uniq, q_uniq, left=np.nan, right=np.nan).astype(np.float32)

    t_interp: np.ndarray | None = None
    if t is not None and np.isfinite(t).sum() >= 10:
        t_sorted = t[order]
        valid_t = np.isfinite(t_sorted)
        # Only average finite temperatures; fall back to NaN if any bin is empty
        t_sum = np.bincount(inv[valid_t], weights=t_sorted[valid_t], minlength=len(v_uniq))
        t_cnt = np.bincount(inv[valid_t], minlength=len(v_uniq))
        has_t = t_cnt > 0
        t_interp = np.interp(
            v_grid, v_uniq[has_t], t_sum[has_t] / t_cnt[has_t], left=np.nan, right=np.nan
        ).astype(np.float32)
    elif temperature is not None:
        t_interp = np.full(len(v_grid), np.nan, dtype=np.float32)

    return q_interp, t_interp


def validate_canonical_tables(cells_df: pd.DataFrame, cycles_df: pd.DataFrame) -> None:
    """Assert schema completeness, unique cell IDs, and physical sanity bounds."""
    missing_cell = set(CELL_REQUIRED_COLS) - set(cells_df.columns)
    if missing_cell:
        raise ValueError(f"cells_df missing columns: {sorted(missing_cell)}")
    missing_cycle = set(CYCLE_REQUIRED_COLS) - set(cycles_df.columns)
    if missing_cycle:
        raise ValueError(f"cycles_df missing columns: {sorted(missing_cycle)}")
    if cells_df["cell_id"].duplicated().any():
        dups = cells_df.loc[cells_df["cell_id"].duplicated(), "cell_id"].tolist()[:5]
        raise ValueError(f"Duplicate cell_id values detected: {dups}")
    if (cells_df["cycle_life"] <= 0).any():
        raise ValueError("All cycle_life values must be strictly positive")
    orphan = set(cycles_df["cell_id"].unique()) - set(cells_df["cell_id"].unique())
    if orphan:
        raise ValueError(f"Cycles reference unknown cell_ids: {sorted(orphan)[:5]}")


def save_canonical_dataset(
    out_dir: str | Path,
    cells_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    curves: dict[str, np.ndarray] | None = None,
) -> None:
    """Persist canonical Parquet tables and optional compressed NPZ curve tensors."""
    validate_canonical_tables(cells_df, cycles_df)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells_df.to_parquet(out / "cells.parquet", index=False)
    cycles_df.to_parquet(out / "cycles.parquet", index=False)
    if curves:
        np.savez_compressed(out / "early_curves.npz", **curves)
