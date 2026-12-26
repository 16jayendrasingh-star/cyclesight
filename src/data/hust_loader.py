"""Loader for the HUST LFP dataset (Ma et al., Energy & Environmental Science 2022).

HUST contains 77 A123 APR18650M1A (1.1 Ah, 3.3 V) LFP/graphite cells cycled at 30 C with
identical charge protocols and diverse multi-stage discharge protocols (DOI: 10.17632/nsc7hnsg4s.2).
Supports either an extracted directory of per-cell `.pkl` files or `our_data.zip`.
"""

from __future__ import annotations

import pickle
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.canonical import CanonicalCell, compute_eol_cycle, resample_discharge_curve

LFP_V_GRID = np.linspace(2.0, 3.6, 1000, dtype=np.float64)
NORM_V_GRID = np.linspace(0.0, 1.0, 200, dtype=np.float64)


def _extract_discharge_arrays(cycle_obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract (voltage, capacity, temperature) for the discharge segment from a HUST cycle entry."""
    if isinstance(cycle_obj, pd.DataFrame):
        if {"Current (mA)", "Time (s)", "Voltage (V)"}.issubset(cycle_obj):
            t = cycle_obj["Time (s)"].to_numpy(dtype=float)
            amps = cycle_obj["Current (mA)"].to_numpy(dtype=float) / 1000
            v = cycle_obj["Voltage (V)"].to_numpy(dtype=float)
            active = amps < 0
            dt = np.diff(t, prepend=t[0])
            if np.any(dt < 0) or not np.isfinite(dt).all():
                raise ValueError("Nonmonotone time inside HUST cycle")
            q = np.cumsum(np.where(active, -amps * dt, 0)) / 3600
            return v[active], q[active], None
        df = cycle_obj
        v_col = _find_col(df.columns, ("voltage", "v", "voltage (v)"))
        q_col = _find_col(df.columns, ("capacity", "qd", "q", "capacity (ah)"))
        i_col = _find_col(df.columns, ("current", "i", "current (a)", "current (ma)"))
        t_col = _find_col(df.columns, ("temperature", "t", "temp"))
        if i_col is not None:
            d_df = df.loc[pd.to_numeric(df[i_col], errors="coerce") < 0]
            if len(d_df) >= 10:
                df = d_df
        v = (
            pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=np.float64)
            if v_col
            else np.array([])
        )
        q = (
            pd.to_numeric(df[q_col], errors="coerce").to_numpy(dtype=np.float64)
            if q_col
            else np.array([])
        )
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64) if t_col else None
        # Normalize mAh -> Ah if capacity exceeds 10
        if len(q) > 0 and np.nanmax(np.abs(q)) > 10.0:
            q = q / 1000.0
        return v, np.abs(q), t

    if isinstance(cycle_obj, dict):
        # Match lowercase aliases
        lower_map = {str(k).lower(): v for k, v in cycle_obj.items()}
        v = _as_float(lower_map.get("voltage (v)", lower_map.get("voltage", lower_map.get("v"))))
        q = _as_float(
            lower_map.get(
                "capacity (ah)", lower_map.get("qd", lower_map.get("capacity", lower_map.get("q")))
            )
        )
        i = _as_float(
            lower_map.get(
                "current (a)",
                lower_map.get("current (ma)", lower_map.get("current", lower_map.get("i"))),
            )
        )
        t = _as_float(lower_map.get("temperature", lower_map.get("t")))
        if len(i) == len(v) and len(i) > 0:
            mask = i < 0
            if mask.sum() >= 10:
                v = v[mask]
                q = q[mask] if len(q) == len(mask) else q
                t = t[mask] if len(t) == len(mask) else t
        if len(q) > 0 and np.nanmax(np.abs(q)) > 10.0:
            q = q / 1000.0
        return v, np.abs(q), t if len(t) > 0 else None

    return np.array([]), np.array([]), None


def _find_col(columns, candidates: tuple[str, ...]) -> str | None:
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    for cand in candidates:
        for low_name, orig in lower.items():
            if cand in low_name:
                return orig
    return None


def _as_float(val: Any) -> np.ndarray:
    if val is None:
        return np.array([], dtype=np.float64)
    return np.asarray(val, dtype=np.float64).ravel()


def parse_hust_cell_object(
    raw_obj: dict[str, Any],
    cell_name: str,
    nominal_capacity_ah: float = 1.1,
    eol_threshold: float = 0.80,
    max_early_k: int = 100,
    v_grid: np.ndarray = LFP_V_GRID,
) -> CanonicalCell:
    """Parse one deserialized HUST cell dictionary into a CanonicalCell."""
    data = raw_obj[cell_name] if cell_name in raw_obj and len(raw_obj) == 1 else raw_obj
    cycles_dict = data.get("data", data.get("cycles", {}))
    if isinstance(cycles_dict, dict):
        sorted_keys = sorted(
            cycles_dict.keys(),
            key=lambda k: int(str(k).split("_")[-1]) if str(k).split("_")[-1].isdigit() else str(k),
        )
        cycle_items = [cycles_dict[k] for k in sorted_keys]
    else:
        cycle_items = list(cycles_dict)

    n_cycles = len(cycle_items)
    q_d = np.full(n_cycles, np.nan, dtype=np.float32)
    q_d_grid = np.full((max_early_k, len(v_grid)), np.nan, dtype=np.float32)
    t_d_grid = np.full((max_early_k, len(v_grid)), np.nan, dtype=np.float32)
    q_d_norm = np.full((max_early_k, len(NORM_V_GRID)), np.nan, dtype=np.float32)
    v_norm_mapped = (v_grid - v_grid[0]) / max(v_grid[-1] - v_grid[0], 1e-6)

    for idx, c_obj in enumerate(cycle_items):
        v, q, t = _extract_discharge_arrays(c_obj)
        if len(q) > 0 and np.isfinite(q).any():
            q_d[idx] = (
                float(np.nanmax(q) - np.nanmin(q)) if np.nanmin(q) > 0.05 else float(np.nanmax(q))
            )
        if idx < max_early_k and len(v) >= 10 and len(q) == len(v):
            q_rel = q - np.nanmin(q) if np.nanmin(q) > 0.05 else q
            q_interp, t_interp = resample_discharge_curve(v, q_rel, v_grid, t)
            q_d_grid[idx] = q_interp
            if t_interp is not None:
                t_d_grid[idx] = t_interp
            valid = np.isfinite(q_interp)
            if valid.sum() >= 10:
                q_d_norm[idx] = np.interp(
                    NORM_V_GRID, v_norm_mapped[valid], q_interp[valid]
                ).astype(np.float32)

    # Prefer stored `rul`/`cycle_life` if present, else compute from capacity threshold
    if not np.isfinite(q_d).any():
        raise ValueError(f"No valid discharge records for {cell_name}")
    # Use a recorded stop as a censoring boundary, not as a measured EOL.
    initial = np.nanmedian(q_d[:5])
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError(f"No initial capacity for {cell_name}")
    nominal_capacity_ah = float(initial)
    cycle_life = int(data.get("cycle_life", 0) or 0)
    if cycle_life <= 0:
        cycle_life = compute_eol_cycle(q_d, nominal_capacity_ah, threshold=eol_threshold)

    qc_flag = "right_censored" if cycle_life == n_cycles else "ok"
    if n_cycles < max_early_k:
        qc_flag = f"short_record_lt_{max_early_k}"

    return CanonicalCell(
        cell_id=f"HUST_{cell_name}",
        dataset="HUST",
        chemistry="LFP",
        batch="hust_all",
        nominal_capacity_ah=nominal_capacity_ah,
        cycle_life=max(cycle_life, 1),
        protocol=str(data.get("protocol", cell_name)),
        ambient_temp_c=30.0,
        qc_flag=qc_flag,
        cycle_index=np.arange(1, n_cycles + 1, dtype=np.int32),
        q_discharge_ah=q_d,
        q_d_grid=q_d_grid,
        t_d_grid=t_d_grid,
        q_d_norm_grid=q_d_norm,
    )


def iter_hust_cells(
    path_or_zip: str | Path,
    nominal_capacity_ah: float = 1.1,
    eol_threshold: float = 0.80,
    max_early_k: int = 100,
) -> Iterator[CanonicalCell]:
    """Iterate CanonicalCell records from HUST `our_data.zip` or extracted folder of `.pkl` files."""
    target = Path(path_or_zip)
    # The Mendeley version ZIP contains one inner ZIP. Process it in temporary storage.
    if target.is_file() and target.suffix.lower() == ".zip":
        import shutil
        import tempfile

        with zipfile.ZipFile(target) as archive:
            nested = [n for n in archive.namelist() if n.endswith("our_data.zip")]
            if nested:
                with tempfile.TemporaryDirectory() as folder:
                    inner = Path(folder) / "our_data.zip"
                    with archive.open(nested[0]) as src, inner.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    yield from iter_hust_cells(
                        inner, nominal_capacity_ah, eol_threshold, max_early_k
                    )
                return
    if target.is_file() and target.suffix.lower() == ".zip":
        with zipfile.ZipFile(target, "r") as zf:
            pkl_names = sorted(n for n in zf.namelist() if n.endswith((".pkl", ".pickle")))
            for member in pkl_names:
                with zf.open(member, "r") as fh:
                    obj = pickle.load(fh)
                stem = Path(member).stem
                if (
                    isinstance(obj, dict)
                    and len(obj) > 5
                    and all(isinstance(v, dict) for v in list(obj.values())[:3])
                ):
                    for cell_key, cell_val in obj.items():
                        yield parse_hust_cell_object(
                            cell_val, str(cell_key), nominal_capacity_ah, eol_threshold, max_early_k
                        )
                else:
                    yield parse_hust_cell_object(
                        obj, stem, nominal_capacity_ah, eol_threshold, max_early_k
                    )
    elif target.is_dir():
        for pkl_path in sorted(target.rglob("*.pkl")):
            with pkl_path.open("rb") as fh:
                obj = pickle.load(fh)
            yield parse_hust_cell_object(
                obj, pkl_path.stem, nominal_capacity_ah, eol_threshold, max_early_k
            )
    else:
        raise FileNotFoundError(f"HUST source not found: {target}")
