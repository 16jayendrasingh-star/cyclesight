"""Publication-grade error metrics and paired statistical significance tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score


def regression_metrics(y_true_cycles: np.ndarray, y_pred_cycles: np.ndarray) -> dict[str, float]:
    """Compute linear-space and log10-space error metrics matching Severson/BatteryML."""
    yt = np.asarray(y_true_cycles, dtype=np.float64)
    yp = np.asarray(y_pred_cycles, dtype=np.float64)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-9)) * 100.0)
    bias = float(np.mean(err))
    r2_lin = float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan")

    yt_log = np.log10(np.maximum(yt, 1.0))
    yp_log = np.log10(np.maximum(yp, 1.0))
    r2_log = float(r2_score(yt_log, yp_log)) if len(yt) >= 2 else float("nan")
    rmse_log = float(np.sqrt(np.mean((yp_log - yt_log) ** 2)))

    return {
        "n": float(len(yt)),
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape,
        "bias": bias,
        "r2_linear": r2_lin,
        "r2_log10": r2_log,
        "rmse_log10": rmse_log,
    }


def paired_bootstrap_delta_rmse(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for RMSE(B) - RMSE(A) (negative means B outperforms A)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ea2 = (np.asarray(pred_a, dtype=np.float64) - yt) ** 2
    eb2 = (np.asarray(pred_b, dtype=np.float64) - yt) ** 2
    n = len(yt)
    rng = np.random.default_rng(seed)

    point_delta = float(np.sqrt(np.mean(eb2)) - np.sqrt(np.mean(ea2)))
    idx = rng.integers(0, n, size=(n_resamples, n))
    deltas = np.sqrt(np.mean(eb2[idx], axis=1)) - np.sqrt(np.mean(ea2[idx], axis=1))
    alpha = 1.0 - confidence
    lo = float(np.quantile(deltas, alpha / 2.0))
    hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    p_two_sided = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))

    return {
        "delta_rmse_b_minus_a": point_delta,
        "ci_low": lo,
        "ci_high": hi,
        "p_value_bootstrap": min(p_two_sided, 1.0),
    }


def paired_wilcoxon_abs_error(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict[str, float]:
    """Non-parametric Wilcoxon signed-rank test on paired |error| (A vs B)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ae_a = np.abs(np.asarray(pred_a, dtype=np.float64) - yt)
    ae_b = np.abs(np.asarray(pred_b, dtype=np.float64) - yt)
    diff = ae_b - ae_a
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust a family of p-values using Holm-Bonferroni step-down correction."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()
