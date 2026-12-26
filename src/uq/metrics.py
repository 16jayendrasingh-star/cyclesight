"""Uncertainty calibration & sharpness metrics for battery RUL prediction intervals."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.uq.conformal import IntervalPrediction


def picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability (fraction of truth inside [lower, upper])."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width (sharpness; smaller is better at valid coverage)."""
    return float(np.mean(np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)))


def winkler_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    """Proper scoring rule balancing interval width with penalty for miscoverage."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    below = np.maximum(lo - yt, 0.0)
    above = np.maximum(yt - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Closed-form Continuous Ranked Probability Score under a Gaussian predictive distribution."""
    yt = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-9)
    z = (yt - m) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def evaluate_intervals(
    y_true: np.ndarray,
    interval: IntervalPrediction,
) -> dict[str, float]:
    """Summarize coverage, sharpness, calibration gap, Winkler score, and group coverage."""
    yt = np.asarray(y_true, dtype=np.float64)
    nominal = 1.0 - interval.alpha
    cov = picp(yt, interval.lower, interval.upper)
    width = mpiw(interval.lower, interval.upper)
    wink = winkler_score(yt, interval.lower, interval.upper, interval.alpha)

    # Worst-group coverage across median life split (short-life vs long-life cells)
    med = float(np.median(yt))
    short_mask = yt <= med
    long_mask = ~short_mask
    cov_short = (
        picp(yt[short_mask], interval.lower[short_mask], interval.upper[short_mask])
        if short_mask.any()
        else float("nan")
    )
    cov_long = (
        picp(yt[long_mask], interval.lower[long_mask], interval.upper[long_mask])
        if long_mask.any()
        else float("nan")
    )

    return {
        "nominal_coverage": float(nominal),
        "picp": cov,
        "coverage_gap": float(cov - nominal),
        "mpiw": width,
        "winkler_score": wink,
        "picp_short_life": cov_short,
        "picp_long_life": cov_long,
        "worst_group_picp": float(np.nanmin([cov_short, cov_long])),
    }
