"""Unit tests verifying zero leakage, canonical schema validation, and split reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.canonical import (
    compute_eol_cycle,
    resample_discharge_curve,
    validate_canonical_tables,
)
from src.data.splits import (
    assert_no_cell_leakage,
    build_lodo_splits,
    build_severson_splits,
    build_stratified_group_kfold,
)


def _synthetic_cells() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(7)
    for b_idx, (batch, count) in enumerate([("batch1", 41), ("batch2", 43), ("batch3", 40)]):
        for i in range(count):
            rows.append(
                {
                    "cell_id": f"MATR_{batch}_c{i:03d}",
                    "dataset": "MATR",
                    "chemistry": "LFP",
                    "nominal_capacity_ah": 1.1,
                    "cycle_life": int(rng.integers(250, 1800)),
                    "n_cycles_recorded": 1200 + b_idx,
                    "batch": batch,
                    "qc_flag": "ok",
                }
            )
    for i in range(15):
        rows.append(
            {
                "cell_id": f"HUST_c{i:03d}",
                "dataset": "HUST",
                "chemistry": "LFP",
                "nominal_capacity_ah": 1.1,
                "cycle_life": int(rng.integers(400, 1400)),
                "n_cycles_recorded": 1000,
                "batch": "hust",
                "qc_flag": "ok",
            }
        )
    return pd.DataFrame(rows)


def test_severson_split_counts_and_zero_leakage() -> None:
    cells = _synthetic_cells()
    splits = build_severson_splits(cells)
    assert len(splits["train"]) == 41
    assert len(splits["primary_test"]) == 43
    assert len(splits["secondary_test"]) == 40
    assert_no_cell_leakage(splits["train"], splits["primary_test"])
    assert_no_cell_leakage(splits["train"], splits["secondary_test"])
    assert_no_cell_leakage(splits["primary_test"], splits["secondary_test"])


def test_leakage_assertion_catches_overlap() -> None:
    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        assert_no_cell_leakage(["c1", "c2"], ["c2", "c3"])


def test_stratified_group_kfold_disjoint_and_complete() -> None:
    cells = _synthetic_cells()
    folds = build_stratified_group_kfold(
        cells, n_splits=5, n_bins=5, seed=42, dataset_filter="MATR"
    )
    assert len(folds) == 5
    seen_val: list[str] = []
    for f in folds:
        assert_no_cell_leakage(f["train"], f["val"])
        seen_val.extend(f["val"])
    assert len(seen_val) == len(set(seen_val)) == 124


def test_lodo_splits_disjoint() -> None:
    cells = _synthetic_cells()
    lodo = build_lodo_splits(cells)
    assert set(lodo.keys()) == {"MATR", "HUST"}
    assert len(lodo["HUST"]["test"]) == 15
    assert_no_cell_leakage(lodo["HUST"]["train"], lodo["HUST"]["test"])


def test_compute_eol_ignores_single_cycle_spike() -> None:
    q = np.linspace(1.1, 0.78, 100)
    q[12] = 0.70  # Single measurement drop must not trigger EOL early
    eol = compute_eol_cycle(q, nominal_capacity_ah=1.1, threshold=0.80, consecutive=2)
    assert eol > 60


def test_resample_discharge_curve_handles_duplicates_and_noise() -> None:
    v = np.array([3.5, 3.5, 3.4, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 3.1, 2.7])
    q = np.linspace(0.0, 1.05, len(v))
    t = np.linspace(30.0, 34.0, len(v))
    grid = np.linspace(2.0, 3.6, 50)
    qg, tg = resample_discharge_curve(v, q, grid, t)
    assert qg.shape == (50,)
    assert tg is not None and tg.shape == (50,)
    assert np.isfinite(qg).sum() > 30
    assert np.isnan(qg[-1])  # 3.6 V outside observed range should not extrapolate


def test_validate_canonical_tables_rejects_duplicates() -> None:
    cells = _synthetic_cells().iloc[[0, 0]].copy()
    cycles = pd.DataFrame(
        {
            "cell_id": [cells["cell_id"].iloc[0]],
            "dataset": ["MATR"],
            "cycle_index": [1],
            "q_discharge_ah": [1.05],
            "q_charge_ah": [1.05],
            "soh": [0.95],
            "ir_ohm": [0.02],
            "t_avg_c": [30.0],
            "t_min_c": [29.0],
            "t_max_c": [31.0],
            "charge_time_s": [600.0],
        }
    )
    with pytest.raises(ValueError, match="Duplicate cell_id"):
        validate_canonical_tables(cells, cycles)
