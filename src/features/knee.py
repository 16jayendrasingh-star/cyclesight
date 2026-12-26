"""Physically grounded battery knee-point detection algorithms.

Implements:
  1. Bacon-Watts (two-segment continuous hinge) regression on smoothed SOH curves
     (Fermín-Cueto et al., Energy and AI 2020) — primary academic standard.
  2. Fallback Kneedle / max perpendicular distance from endpoint chord.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter


def smooth_soh(soh: np.ndarray, window: int = 15, polyorder: int = 2) -> np.ndarray:
    """Smooth noisy capacity/SOH sequence with Savitzky-Golay filtering."""
    y = np.asarray(soh, dtype=np.float64).copy()
    valid = np.isfinite(y)
    if valid.sum() < 7:
        return y
    idx = np.arange(len(y))
    y = np.interp(idx, idx[valid], y[valid])
    w = min(window, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if w <= polyorder:
        return y
    return savgol_filter(y, window_length=w, polyorder=polyorder)


def detect_knee_bacon_watts(
    cycles: np.ndarray,
    soh: np.ndarray,
    min_frac: float = 0.15,
    max_frac: float = 0.92,
) -> float:
    """Estimate knee-point cycle via continuous piecewise-linear hinge fit (Bacon-Watts).

    Fits y(x) = a0 + a1*(x - x_k) + a2*(x - x_k)*I(x > x_k) minimizing SSE over knee x_k,
    enforcing a downward bend (a2 < 0). Returns NaN if curve shows no meaningful knee.
    """
    x = np.asarray(cycles, dtype=np.float64)
    y = smooth_soh(soh)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 25:
        return float("nan")

    x_lo = x[0] + min_frac * (x[-1] - x[0])
    x_hi = x[0] + max_frac * (x[-1] - x[0])
    if x_hi <= x_lo:
        return float("nan")

    def _sse(x_k: float) -> float:
        d = x - x_k
        design = np.column_stack([np.ones_like(d), d, np.maximum(d, 0.0)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        if coef[2] >= 0:  # Must accelerate downward after knee
            return float("inf")
        resid = y - design @ coef
        return float(np.dot(resid, resid))

    # Coarse grid then bounded refinement to avoid local minima
    grid = np.linspace(x_lo, x_hi, 30)
    vals = [_sse(float(g)) for g in grid]
    best_i = int(np.argmin(vals))
    if not np.isfinite(vals[best_i]):
        return detect_knee_chord(x, y)

    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    res = minimize_scalar(_sse, bounds=(lo, hi), method="bounded")
    return float(res.x) if np.isfinite(res.fun) else float(grid[best_i])


def detect_knee_chord(cycles: np.ndarray, soh: np.ndarray) -> float:
    """Kneedle fallback: cycle maximizing positive distance above the start-to-end chord."""
    x = np.asarray(cycles, dtype=np.float64)
    y = np.asarray(soh, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 10:
        return float("nan")
    dx = max(x[-1] - x[0], 1e-9)
    dy = y[-1] - y[0]
    chord = y[0] + (x - x[0]) * (dy / dx)
    diff = y - chord
    return float(x[int(np.argmax(diff))])
