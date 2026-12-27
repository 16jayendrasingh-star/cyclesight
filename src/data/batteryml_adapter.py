"""Adapter for Battery Archive / Microsoft BatteryML CRUSH multi-chemistry datasets.

Handles SNL, HNEI, UL_PUR (`_cycle_data.csv` + `_timeseries.csv` pairs) cleanly and maps
CALCE/RWTH preprocessed BatteryML pickles or CSV exports into CycleSight's CanonicalCell format.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.canonical import CanonicalCell, compute_eol_cycle, resample_discharge_curve

NORM_V_GRID = np.linspace(0.0, 1.0, 200, dtype=np.float64)

CHEMISTRY_BY_DATASET = {
    "CALCE": "LCO",
    "RWTH": "NMC",
    "HNEI": "NMC_LCO",
    "UL_PUR": "NCA",
}

VOLTAGE_WINDOWS = {
    "LFP": (2.0, 3.6),
    "LCO": (2.7, 4.2),
    "NMC": (2.5, 4.2),
    "NCA": (2.5, 4.2),
    "NMC_LCO": (2.7, 4.2),
}


def _infer_chemistry(dataset: str, stem: str) -> str:
    upper = stem.upper()
    for chem in ("LFP", "NMC_LCO", "NMC", "NCA", "LCO"):
        if chem in upper:
            return chem
    return CHEMISTRY_BY_DATASET.get(dataset.upper(), "UNKNOWN")


def _infer_temp_c(stem: str) -> float:
    import re

    m = re.search(r"_(-?\d+)C_", stem, flags=re.IGNORECASE)
    return float(m.group(1)) if m else float("nan")


def iter_battery_archive_cells(
    folder: str | Path,
    dataset_name: str,
    eol_threshold: float = 0.80,
    max_early_k: int = 100,
) -> Iterator[CanonicalCell]:
    """Load paired `*_cycle_data.csv` / `*_timeseries.csv` files from Battery Archive."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    cycle_files = sorted(root.glob("*_cycle_data.csv"))
    for cyc_path in cycle_files:
        stem = cyc_path.name.replace("_cycle_data.csv", "")
        ts_path = root / f"{stem}_timeseries.csv"

        cyc_df = pd.read_csv(cyc_path)
        lower_cols = {c.strip().lower(): c for c in cyc_df.columns}
        cyc_col = lower_cols.get("cycle_index")
        qd_col = lower_cols.get("discharge_capacity (ah)")
        qc_col = lower_cols.get("charge_capacity (ah)")
        t_min_col = lower_cols.get("min_temperature (c)")
        t_max_col = lower_cols.get("max_temperature (c)")
        t_avg_col = lower_cols.get("avg_temperature (c)")
        ct_col = lower_cols.get("charge_time (s)")

        if cyc_col is None or qd_col is None:
            continue

        cyc_df = (
            cyc_df.assign(_cycle=pd.to_numeric(cyc_df[cyc_col], errors="coerce"))
            .dropna(subset=["_cycle"])
            .sort_values("_cycle")
        )
        if cyc_df._cycle.duplicated().any():
            raise ValueError(f"Duplicate cycle in {cyc_path.name}")
        cyc_idx = pd.to_numeric(cyc_df[cyc_col], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        q_d = pd.to_numeric(cyc_df[qd_col], errors="coerce").to_numpy(dtype=np.float32)
        if len(q_d) < 5 or not np.isfinite(q_d).any():
            continue

        # Nominal capacity estimated robustly from the early plateau (cycles 2..10 median)
        early_slice = q_d[1 : min(10, len(q_d))]
        nominal = (
            float(np.nanmedian(early_slice))
            if np.isfinite(early_slice).any()
            else float(np.nanmax(q_d))
        )
        if nominal <= 0:
            continue

        q_c = (
            pd.to_numeric(cyc_df[qc_col], errors="coerce").to_numpy(dtype=np.float32)
            if qc_col
            else np.array([], dtype=np.float32)
        )
        t_min = (
            pd.to_numeric(cyc_df[t_min_col], errors="coerce").to_numpy(dtype=np.float32)
            if t_min_col
            else np.array([], dtype=np.float32)
        )
        t_max = (
            pd.to_numeric(cyc_df[t_max_col], errors="coerce").to_numpy(dtype=np.float32)
            if t_max_col
            else np.array([], dtype=np.float32)
        )
        t_avg = (
            pd.to_numeric(cyc_df[t_avg_col], errors="coerce").to_numpy(dtype=np.float32)
            if t_avg_col
            else np.array([], dtype=np.float32)
        )
        ct = (
            pd.to_numeric(cyc_df[ct_col], errors="coerce").to_numpy(dtype=np.float32)
            if ct_col
            else np.array([], dtype=np.float32)
        )

        chemistry = _infer_chemistry(dataset_name, stem)
        v_min, v_max = VOLTAGE_WINDOWS.get(chemistry, (2.5, 4.2))
        v_norm_grid = np.linspace(v_min, v_max, len(NORM_V_GRID), dtype=np.float64)

        q_d_norm = np.full((max_early_k, len(NORM_V_GRID)), np.nan, dtype=np.float32)
        if ts_path.exists():
            ts_df = pd.read_csv(ts_path)
            tcols = {c.strip().lower(): c for c in ts_df.columns}
            tc = tcols.get("cycle_index")
            tv = tcols.get("voltage (v)")
            ti = tcols.get("current (a)")
            tq = tcols.get("discharge_capacity (ah)")
            if tc and tv and tq:
                early_ts = ts_df.loc[ts_df[tc] <= max_early_k]
                for c_num, grp in early_ts.groupby(tc):
                    c_idx = int(c_num) - 1
                    if not (0 <= c_idx < max_early_k):
                        continue
                    g = grp
                    if ti:
                        dg = grp.loc[pd.to_numeric(grp[ti], errors="coerce") < -0.02]
                        if len(dg) >= 10:
                            g = dg
                    q_interp, _ = resample_discharge_curve(
                        g[tv].to_numpy(), g[tq].to_numpy(), v_norm_grid
                    )
                    # Store normalized capacity (divided by nominal) for cross-chemistry compatibility
                    q_d_norm[c_idx] = q_interp / float(nominal)

        eol = compute_eol_cycle(q_d, nominal, threshold=eol_threshold)
        qc_flag = "right_censored" if eol >= len(q_d) else "ok"
        if len(q_d) < max_early_k:
            qc_flag = f"short_record_lt_{max_early_k}"

        yield CanonicalCell(
            cell_id=f"{dataset_name}_{stem}",
            dataset=dataset_name,
            chemistry=chemistry,
            batch=dataset_name.lower(),
            nominal_capacity_ah=nominal,
            cycle_life=max(eol, 1),
            protocol=stem,
            ambient_temp_c=_infer_temp_c(stem),
            qc_flag=qc_flag,
            cycle_index=cyc_idx,
            q_discharge_ah=q_d,
            q_charge_ah=q_c,
            t_avg_c=t_avg,
            t_min_c=t_min,
            t_max_c=t_max,
            charge_time_s=ct,
            q_d_norm_grid=q_d_norm,
        )
