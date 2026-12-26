"""Early-cycle electrochemical feature engineering (Tier 0 Severson & Tier 1 physics suite).

Supports arbitrary horizon cutoff K and baseline cycle c0, with an explicit toggle for
thermocouple features (`include_temperature`) to ablate cross-dataset sensor availability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew

# Exact feature names for Tier 0 Severson et al. (Nature Energy, 2019) Table 1 reproductions
SEVERSON_VARIANCE_FEATURES = ["dq_var_log10"]
SEVERSON_DISCHARGE_FEATURES = [
    "dq_min_log10",
    "dq_var_log10",
    "dq_skew_log10",
    "dq_kurt_log10",
    "qd_c2",
    "qd_max_minus_c2",
]
SEVERSON_FULL_FEATURES = [
    "dq_min_log10",
    "dq_var_log10",
    "qd_fade_slope_2_k",
    "qd_fade_intercept_2_k",
    "qd_c2",
    "chargetime_avg_first5",
    "temp_integral_2_k",
    "ir_min_2_k",
    "ir_diff_k_minus_2",
]


def _safe_log10_abs(val: float, eps: float = 1e-12) -> float:
    return float(np.log10(max(abs(val), eps)))


def _safe_linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(x[mask], y[mask], deg=1)
    return float(slope), float(intercept)


def _compute_dqdv_features(
    q_c0: np.ndarray,
    q_k: np.ndarray,
    v_grid: np.ndarray,
    prefix: str = "dqdv",
) -> dict[str, float]:
    """Extract Incremental Capacity Analysis (dQ/dV) peak shift, height decay, FWHM, and area."""
    feats = {
        f"{prefix}_peak_v_shift": float("nan"),
        f"{prefix}_peak_h_ratio": float("nan"),
        f"{prefix}_peak_h_diff": float("nan"),
        f"{prefix}_area_ratio": float("nan"),
        f"{prefix}_l2_diff": float("nan"),
    }
    valid = np.isfinite(q_c0) & np.isfinite(q_k)
    if valid.sum() < 50:
        return feats

    v = v_grid[valid]
    dv = float(np.median(np.diff(v)))
    if dv <= 0:
        return feats

    win = min(31, int(valid.sum()) // 4 * 2 + 1)
    win = max(win, 7)
    ic_c0 = np.gradient(savgol_filter(q_c0[valid], win, 3), dv)
    ic_k = np.gradient(savgol_filter(q_k[valid], win, 3), dv)

    # Use magnitude because Q_d(V) decreases or increases depending on convention
    a_c0 = np.abs(ic_c0)
    a_k = np.abs(ic_k)
    idx0 = int(np.argmax(a_c0))
    idxk = int(np.argmax(a_k))
    h0 = float(a_c0[idx0])
    hk = float(a_k[idxk])
    area0 = float(np.trapezoid(a_c0, v))
    areak = float(np.trapezoid(a_k, v))

    feats[f"{prefix}_peak_v_shift"] = float(v[idxk] - v[idx0])
    feats[f"{prefix}_peak_h_ratio"] = float(hk / max(h0, 1e-9))
    feats[f"{prefix}_peak_h_diff"] = float(hk - h0)
    feats[f"{prefix}_area_ratio"] = float(areak / max(area0, 1e-9))
    feats[f"{prefix}_l2_diff"] = float(np.sqrt(np.mean((a_k - a_c0) ** 2)))
    return feats


def _compute_dvdq_features(
    q_c0: np.ndarray,
    q_k: np.ndarray,
    v_grid: np.ndarray,
    prefix: str = "dvdq",
) -> dict[str, float]:
    """Extract Differential Voltage Analysis (dV/dQ) summary shifts across uniform Q grid."""
    feats = {
        f"{prefix}_std_diff": float("nan"),
        f"{prefix}_max_diff": float("nan"),
        f"{prefix}_l2_diff": float("nan"),
    }
    valid = np.isfinite(q_c0) & np.isfinite(q_k)
    if valid.sum() < 50:
        return feats
    v = v_grid[valid]
    try:
        q_lo = max(float(np.min(q_c0[valid])), float(np.min(q_k[valid])))
        q_hi = min(float(np.max(q_c0[valid])), float(np.max(q_k[valid])))
        if q_hi - q_lo < 0.05:
            return feats
        q_common = np.linspace(q_lo + 0.05 * (q_hi - q_lo), q_hi - 0.05 * (q_hi - q_lo), 200)
        # Invert Q(V) -> V(Q) on sorted Q
        o0 = np.argsort(q_c0[valid])
        ok = np.argsort(q_k[valid])
        v0 = np.interp(q_common, q_c0[valid][o0], v[o0])
        vk = np.interp(q_common, q_k[valid][ok], v[ok])
        dq = float(q_common[1] - q_common[0])
        dv0 = np.gradient(savgol_filter(v0, 15, 2), dq)
        dvk = np.gradient(savgol_filter(vk, 15, 2), dq)
        diff = np.abs(dvk) - np.abs(dv0)
        feats[f"{prefix}_std_diff"] = float(np.std(diff))
        feats[f"{prefix}_max_diff"] = float(np.max(np.abs(diff)))
        feats[f"{prefix}_l2_diff"] = float(np.sqrt(np.mean(diff**2)))
    except Exception:
        pass
    return feats


def extract_cell_features(
    cycles_df: pd.DataFrame,
    q_d_grid: np.ndarray | None,
    v_grid: np.ndarray,
    cutoff_k: int = 100,
    baseline_c0: int = 10,
    include_temperature: bool = True,
) -> dict[str, float]:
    """Compute Tier 0 + Tier 1 early-cycle feature dict for a single cell up to cutoff_k."""
    df = cycles_df.sort_values("cycle_index").reset_index(drop=True)
    early = df.loc[df["cycle_index"] <= cutoff_k]
    if len(early) < 3:
        return {}

    c_idx = early["cycle_index"].to_numpy(dtype=np.float64)
    qd = early["q_discharge_ah"].to_numpy(dtype=np.float64)
    soh = early["soh"].to_numpy(dtype=np.float64)
    ir = early["ir_ohm"].to_numpy(dtype=np.float64)
    t_avg = early["t_avg_c"].to_numpy(dtype=np.float64)
    ct = early["charge_time_s"].to_numpy(dtype=np.float64)

    feats: dict[str, float] = {}

    # --- Capacity fade features (cycles 2..K) ---
    m2 = c_idx >= 2
    qd_c2 = float(qd[1]) if len(qd) >= 2 and np.isfinite(qd[1]) else float(np.nanmedian(qd[:3]))
    soh_c2 = (
        float(soh[1]) if len(soh) >= 2 and np.isfinite(soh[1]) else float(np.nanmedian(soh[:3]))
    )
    slope, intercept = _safe_linfit(c_idx[m2], qd[m2])
    soh_slope, soh_intercept = _safe_linfit(c_idx[m2], soh[m2])

    # Late-window early slope (second half of [2, K]) captures early knee curvature
    mid = max(2, cutoff_k // 2)
    m_late = c_idx >= mid
    late_slope, _ = _safe_linfit(c_idx[m_late], qd[m_late])

    feats["qd_c2"] = qd_c2
    feats["soh_c2"] = soh_c2
    feats["qd_max_minus_c2"] = (
        float(np.nanmax(qd[m2]) - qd_c2) if np.isfinite(qd[m2]).any() else float("nan")
    )
    feats["qd_k_minus_c2"] = float(qd[-1] - qd_c2) if np.isfinite(qd[-1]) else float("nan")
    feats["qd_fade_slope_2_k"] = slope
    feats["qd_fade_intercept_2_k"] = intercept
    feats["soh_fade_slope_2_k"] = soh_slope
    feats["soh_fade_intercept_2_k"] = soh_intercept
    feats["qd_fade_curvature"] = (
        float(late_slope - slope)
        if np.isfinite(late_slope) and np.isfinite(slope)
        else float("nan")
    )
    feats["qd_std_2_k"] = float(np.nanstd(qd[m2])) if np.isfinite(qd[m2]).any() else float("nan")

    # --- Internal resistance & charge-time kinetics ---
    ir_valid = ir[m2]
    feats["ir_min_2_k"] = (
        float(np.nanmin(ir_valid)) if np.isfinite(ir_valid).any() else float("nan")
    )
    feats["ir_mean_2_k"] = (
        float(np.nanmean(ir_valid)) if np.isfinite(ir_valid).any() else float("nan")
    )
    ir_c2 = float(ir[1]) if len(ir) >= 2 and np.isfinite(ir[1]) else float("nan")
    ir_ck = float(ir[-1]) if np.isfinite(ir[-1]) else float("nan")
    feats["ir_diff_k_minus_2"] = (
        float(ir_ck - ir_c2) if np.isfinite(ir_c2) and np.isfinite(ir_ck) else float("nan")
    )
    ir_slope, _ = _safe_linfit(c_idx[m2], ir_valid)
    feats["ir_slope_2_k"] = ir_slope

    ct_first5 = ct[1 : min(6, len(ct))]
    feats["chargetime_avg_first5"] = (
        float(np.nanmean(ct_first5)) if np.isfinite(ct_first5).any() else float("nan")
    )
    ct_slope, _ = _safe_linfit(c_idx[m2], ct[m2])
    feats["chargetime_slope_2_k"] = ct_slope
    feats["chargetime_ratio_k_to_2"] = (
        float(ct[-1] / max(ct[1], 1e-6))
        if len(ct) >= 2 and np.isfinite(ct[-1]) and np.isfinite(ct[1])
        else float("nan")
    )

    # --- Thermal features (optional ablation toggle) ---
    if include_temperature:
        valid_t = np.isfinite(c_idx[m2]) & np.isfinite(t_avg[m2])
        feats["temp_integral_2_k"] = (
            float(np.trapezoid(t_avg[m2][valid_t], c_idx[m2][valid_t]))
            if valid_t.sum() >= 2
            else float("nan")
        )
        feats["temp_mean_2_k"] = (
            float(np.nanmean(t_avg[m2])) if np.isfinite(t_avg[m2]).any() else float("nan")
        )
        feats["temp_max_2_k"] = (
            float(np.nanmax(t_avg[m2])) if np.isfinite(t_avg[m2]).any() else float("nan")
        )
        t_slope, _ = _safe_linfit(c_idx[m2], t_avg[m2])
        feats["temp_slope_2_k"] = t_slope

    # --- Differential discharge curve ΔQ(V), dQ/dV, and dV/dQ ---
    if q_d_grid is not None and q_d_grid.shape[0] >= cutoff_k and baseline_c0 < cutoff_k:
        q_c0 = q_d_grid[baseline_c0 - 1].astype(np.float64)
        q_k = q_d_grid[cutoff_k - 1].astype(np.float64)
        dq = q_k - q_c0
        valid_dq = np.isfinite(dq)
        if valid_dq.sum() >= 20:
            d = dq[valid_dq]
            feats["dq_min_log10"] = _safe_log10_abs(float(np.min(d)))
            feats["dq_var_log10"] = _safe_log10_abs(float(np.var(d)))
            feats["dq_mean_log10"] = _safe_log10_abs(float(np.mean(d)))
            feats["dq_skew_log10"] = _safe_log10_abs(float(skew(d)))
            feats["dq_kurt_log10"] = _safe_log10_abs(float(kurtosis(d)))
            feats["dq_iqr_log10"] = _safe_log10_abs(
                float(np.percentile(d, 75) - np.percentile(d, 25))
            )
            feats["dq_p10"] = float(np.percentile(d, 10))
            feats["dq_p90"] = float(np.percentile(d, 90))
            feats["de_integral"] = float(np.trapezoid(d, v_grid[valid_dq]))
            # Multi-scale mid-horizon ΔQ(V) variance if K > 2 * baseline_c0
            mid_idx = max(baseline_c0, cutoff_k // 2) - 1
            dq_mid = q_d_grid[mid_idx].astype(np.float64) - q_c0
            vm = np.isfinite(dq_mid)
            feats["dq_mid_var_log10"] = (
                _safe_log10_abs(float(np.var(dq_mid[vm]))) if vm.sum() >= 20 else float("nan")
            )
            feats.update(_compute_dqdv_features(q_c0, q_k, v_grid))
            feats.update(_compute_dvdq_features(q_c0, q_k, v_grid))

    return feats


def build_feature_table(
    cells_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    curves_map: dict[str, np.ndarray],
    v_grid: np.ndarray,
    cutoff_k: int = 100,
    baseline_c0: int = 10,
    include_temperature: bool = True,
) -> pd.DataFrame:
    """Build a cell-indexed feature matrix (one row per cell) at horizon cutoff_k."""
    grouped = {cid: grp for cid, grp in cycles_df.groupby("cell_id", sort=False)}
    rows: list[dict[str, float | str | int]] = []
    for rec in cells_df.itertuples(index=False):
        cid = str(rec.cell_id)
        if cid not in grouped:
            continue
        q_grid = curves_map.get(cid)
        c0 = min(baseline_c0, max(2, cutoff_k // 2))
        feat = extract_cell_features(
            grouped[cid],
            q_grid,
            v_grid,
            cutoff_k=cutoff_k,
            baseline_c0=c0,
            include_temperature=include_temperature,
        )
        if not feat:
            continue
        row: dict[str, float | str | int] = {
            "cell_id": cid,
            "dataset": str(rec.dataset),
            "chemistry": str(rec.chemistry),
            "batch": str(rec.batch),
            "cycle_life": int(rec.cycle_life),
            "cutoff_k": int(cutoff_k),
        }
        row.update(feat)
        rows.append(row)
    return pd.DataFrame(rows)
