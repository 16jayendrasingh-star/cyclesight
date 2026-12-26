"""Streaming HDF5 loader for MIT-Stanford MATR (Severson 2019) and CLO (Attia 2020) .mat v7.3 files.

MATLAB v7.3 files are HDF5 containers with object references. We stream one cell at a time
and immediately close/release arrays so memory usage stays well below raw file size (~3 GB/batch).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np

from src.data.canonical import CanonicalCell, compute_eol_cycle, resample_discharge_curve

LFP_V_GRID = np.linspace(2.0, 3.6, 1000, dtype=np.float64)
NORM_V_GRID = np.linspace(0.0, 1.0, 200, dtype=np.float64)


def _decode_hdf5_string(f: h5py.File, ref_or_ds) -> str:
    """Decode a MATLAB char array stored in HDF5 (uint16/uint8 column vector)."""
    arr = f[ref_or_ds][()] if isinstance(ref_or_ds, h5py.Reference) else np.asarray(ref_or_ds)
    if arr.size == 0:
        return ""
    if arr.dtype.kind in ("U", "S"):
        return str(arr.flat[0])
    chars = [chr(int(c)) for c in arr.ravel() if int(c) > 0]
    return "".join(chars).strip()


def _read_1d(f: h5py.File, obj, key: str) -> np.ndarray:
    """Safely dereference and flatten a 1D numeric dataset inside an HDF5 group."""
    if key not in obj:
        return np.array([], dtype=np.float32)
    data = obj[key][()]
    if data.dtype == object or isinstance(data.flat[0] if data.size else None, h5py.Reference):
        data = f[data.flat[0]][()]
    return np.asarray(data, dtype=np.float32).ravel()


def iter_mat_v73_cells(
    mat_path: str | Path,
    batch_name: str,
    dataset_name: str = "MATR",
    chemistry: str = "LFP",
    nominal_capacity_ah: float = 1.1,
    eol_threshold: float = 0.80,
    max_early_k: int = 100,
    v_grid: np.ndarray = LFP_V_GRID,
) -> Iterator[CanonicalCell]:
    """Yield CanonicalCell objects one by one from a Severson/Attia MATLAB v7.3 batch file."""
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(f"MAT v7.3 file not found: {path}")

    with h5py.File(path, "r") as f:
        if "batch" not in f:
            raise KeyError(f"Expected top-level 'batch' group in {path}, got {list(f.keys())}")
        batch = f["batch"]
        n_cells = int(batch["summary"].shape[0])

        for i in range(n_cells):
            cell_id = f"{dataset_name}_{batch_name}_c{i:03d}"
            summary_grp = f[batch["summary"][i, 0]]
            cycles_grp = f[batch["cycles"][i, 0]]

            # Policy string if present
            protocol = "unknown"
            if "policy_readable" in batch:
                try:
                    protocol = _decode_hdf5_string(f, batch["policy_readable"][i, 0])
                except Exception:
                    protocol = "unknown"

            # Summary vectors
            q_d = _read_1d(f, summary_grp, "QDischarge")
            q_c = _read_1d(f, summary_grp, "QCharge")
            ir = _read_1d(f, summary_grp, "IR")
            t_avg = _read_1d(f, summary_grp, "Tavg")
            t_min = _read_1d(f, summary_grp, "Tmin")
            t_max = _read_1d(f, summary_grp, "Tmax")
            chargetime = _read_1d(f, summary_grp, "chargetime")
            cyc = _read_1d(f, summary_grp, "cycle")

            if len(q_d) == 0:
                continue
            if len(cyc) != len(q_d):
                cyc = np.arange(1, len(q_d) + 1, dtype=np.float32)

            # Cycle life: prefer stored label when finite & positive, else compute from QDischarge
            cycle_life = 0
            if "cycle_life" in batch:
                try:
                    cl_arr = f[batch["cycle_life"][i, 0]][()]
                    val = float(np.asarray(cl_arr).ravel()[0])
                    if np.isfinite(val) and val > 0:
                        cycle_life = int(round(val))
                except Exception:
                    cycle_life = 0
            if cycle_life <= 0:
                cycle_life = compute_eol_cycle(q_d, nominal_capacity_ah, threshold=eol_threshold)

            # Quality flags
            qc_flags: list[str] = []
            if len(q_d) < max_early_k:
                qc_flags.append(f"short_record_lt_{max_early_k}")
            if np.nanmax(q_d) > 1.5 * nominal_capacity_ah or np.nanmin(q_d) < 0:
                qc_flags.append("capacity_spike_or_negative")
            if len(t_avg) > 0 and (np.nanmax(t_avg) > 65.0 or np.nanmin(t_avg) < 5.0):
                qc_flags.append("thermocouple_anomaly")
            qc_flag = "ok" if not qc_flags else ";".join(qc_flags)

            # Extract early-cycle resampled curves (cycles 1..max_early_k)
            n_early = min(max_early_k, int(cycles_grp["V"].shape[0]) if "V" in cycles_grp else 0)
            q_d_grid = np.full((max_early_k, len(v_grid)), np.nan, dtype=np.float32)
            t_d_grid = np.full((max_early_k, len(v_grid)), np.nan, dtype=np.float32)
            q_d_norm = np.full((max_early_k, len(NORM_V_GRID)), np.nan, dtype=np.float32)

            has_qdlin = "Qdlin" in cycles_grp
            has_tdlin = "Tdlin" in cycles_grp
            v_norm_mapped = (v_grid - v_grid[0]) / max(v_grid[-1] - v_grid[0], 1e-6)

            for c_idx in range(n_early):
                if has_qdlin:
                    qdlin = np.asarray(
                        f[cycles_grp["Qdlin"][c_idx, 0]][()], dtype=np.float32
                    ).ravel()
                    if len(qdlin) == len(v_grid):
                        q_d_grid[c_idx] = qdlin
                        q_d_norm[c_idx] = np.interp(NORM_V_GRID, v_norm_mapped, qdlin).astype(
                            np.float32
                        )
                        if has_tdlin:
                            tdlin = np.asarray(
                                f[cycles_grp["Tdlin"][c_idx, 0]][()], dtype=np.float32
                            ).ravel()
                            if len(tdlin) == len(v_grid):
                                t_d_grid[c_idx] = tdlin
                        continue

                # Fallback: resample directly from raw V, Qd, T
                if "V" in cycles_grp and "Qd" in cycles_grp:
                    v_raw = np.asarray(f[cycles_grp["V"][c_idx, 0]][()], dtype=np.float32).ravel()
                    q_raw = np.asarray(f[cycles_grp["Qd"][c_idx, 0]][()], dtype=np.float32).ravel()
                    t_raw = (
                        np.asarray(f[cycles_grp["T"][c_idx, 0]][()], dtype=np.float32).ravel()
                        if "T" in cycles_grp
                        else None
                    )
                    # Restrict to discharge segment where I < 0 if current vector exists
                    if "I" in cycles_grp:
                        i_raw = np.asarray(
                            f[cycles_grp["I"][c_idx, 0]][()], dtype=np.float32
                        ).ravel()
                        if len(i_raw) == len(v_raw):
                            d_mask = i_raw < -0.05
                            if d_mask.sum() >= 10:
                                v_raw = v_raw[d_mask]
                                q_raw = q_raw[d_mask]
                                if t_raw is not None and len(t_raw) == len(d_mask):
                                    t_raw = t_raw[d_mask]
                    q_interp, t_interp = resample_discharge_curve(v_raw, q_raw, v_grid, t_raw)
                    q_d_grid[c_idx] = q_interp
                    if t_interp is not None:
                        t_d_grid[c_idx] = t_interp
                    valid = np.isfinite(q_interp)
                    if valid.sum() >= 10:
                        q_d_norm[c_idx] = np.interp(
                            NORM_V_GRID, v_norm_mapped[valid], q_interp[valid]
                        ).astype(np.float32)

            yield CanonicalCell(
                cell_id=cell_id,
                dataset=dataset_name,
                chemistry=chemistry,
                batch=batch_name,
                nominal_capacity_ah=nominal_capacity_ah,
                cycle_life=cycle_life,
                protocol=protocol,
                ambient_temp_c=30.0,
                qc_flag=qc_flag,
                cycle_index=cyc.astype(np.int32),
                q_discharge_ah=q_d,
                q_charge_ah=q_c,
                ir_ohm=ir,
                t_avg_c=t_avg,
                t_min_c=t_min,
                t_max_c=t_max,
                charge_time_s=chargetime,
                q_d_grid=q_d_grid,
                t_d_grid=t_d_grid,
                q_d_norm_grid=q_d_norm,
            )
