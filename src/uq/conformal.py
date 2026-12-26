"""Distribution-free Conformal Prediction suite for early-cycle & rolling RUL intervals.

Implements:
  1. Split Conformal Prediction (SCP)
  2. Normalized (Locally Weighted) Conformal Prediction
  3. CV+ / Jackknife+ Conformal Prediction (Barber et al., Annals of Statistics 2021)
  4. Adaptive Conformal Inference (ACI; Gibbs & Candès, NeurIPS 2021) for shift adaptation
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class IntervalPrediction:
    """Point prediction and lower/upper conformal interval bounds (in log10 or cycle space)."""

    y_pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float

    def to_cycle_space(self) -> IntervalPrediction:
        """Transform log10 intervals back to strictly positive cycle counts."""
        return IntervalPrediction(
            y_pred=np.power(10.0, np.clip(self.y_pred, 0.0, 5.0)),
            lower=np.power(10.0, np.clip(self.lower, 0.0, 5.0)),
            upper=np.power(10.0, np.clip(self.upper, 0.0, 5.0)),
            alpha=self.alpha,
        )


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample valid conformal quantile at level ceil((n+1)*(1-alpha))/n."""
    s = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = len(s)
    if n == 0:
        raise ValueError("Calibration scores cannot be empty")
    if not 0 < alpha < 1 or not np.isfinite(s).all():
        raise ValueError("Calibration needs finite scores and alpha between zero and one")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    rank = min(max(rank, 1), n)
    return float(s[rank - 1])


def split_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    y_test_pred: np.ndarray,
    alpha: float = 0.10,
) -> IntervalPrediction:
    """Standard finite-sample Split Conformal Prediction intervals."""
    scores = np.abs(np.asarray(y_cal_true) - np.asarray(y_cal_pred))
    q_hat = _conformal_quantile(scores, alpha)
    yp = np.asarray(y_test_pred, dtype=np.float64)
    return IntervalPrediction(y_pred=yp, lower=yp - q_hat, upper=yp + q_hat, alpha=alpha)


def normalized_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    sigma_cal: np.ndarray,
    y_test_pred: np.ndarray,
    sigma_test: np.ndarray,
    alpha: float = 0.10,
    eps: float = 1e-4,
) -> IntervalPrediction:
    """Locally weighted (normalized) conformal prediction scaling residuals by predicted sigma."""
    sc_cal = np.maximum(np.asarray(sigma_cal, dtype=np.float64), eps)
    sc_test = np.maximum(np.asarray(sigma_test, dtype=np.float64), eps)
    scores = np.abs(np.asarray(y_cal_true) - np.asarray(y_cal_pred)) / sc_cal
    q_hat = _conformal_quantile(scores, alpha)
    yp = np.asarray(y_test_pred, dtype=np.float64)
    radius = q_hat * sc_test
    return IntervalPrediction(y_pred=yp, lower=yp - radius, upper=yp + radius, alpha=alpha)


def cv_plus_intervals(
    y_oof_true: np.ndarray,
    y_oof_pred: np.ndarray,
    test_preds_per_fold: np.ndarray,
    alpha: float = 0.10,
) -> IntervalPrediction:
    """Barber et al. (2021) CV+ / Jackknife+ prediction intervals across K folds.

    Args:
        y_oof_true: shape (n_train,) true values on out-of-fold points.
        y_oof_pred: shape (n_train,) out-of-fold predictions matching y_oof_true.
        test_preds_per_fold: shape (n_train, n_test) predictions where
            each calibration point i is paired with its fold model's test prediction.
    """
    truth = np.asarray(y_oof_true, dtype=np.float64)
    predicted = np.asarray(y_oof_pred, dtype=np.float64)
    if truth.ndim != 1 or predicted.shape != truth.shape:
        raise ValueError("Expected matching one-dimensional cell outcomes")
    residuals = np.abs(truth - predicted)
    tp = np.asarray(test_preds_per_fold, dtype=np.float64)
    if not np.isfinite(residuals).all() or not np.isfinite(tp).all() or residuals.ndim != 1:
        raise ValueError("CV+ needs finite per-cell errors and predictions")
    n_cal = len(residuals)
    if tp.ndim != 2 or tp.shape[0] != n_cal:
        raise ValueError(
            f"test_preds_per_fold must have shape (n_cal={n_cal}, n_test), got {tp.shape}"
        )

    lower_candidates = tp - residuals[:, None]  # (n_cal, n_test)
    upper_candidates = tp + residuals[:, None]

    # Use one-based order statistics. Interpolation can narrow either bound.
    rank = math.floor((n_cal + 1) * alpha)
    if not 0 < alpha < 0.5 or rank < 1:
        raise ValueError("CV+ requires enough calibration cells for the requested tail")
    lower = np.sort(lower_candidates, axis=0)[rank - 1]
    upper = np.sort(upper_candidates, axis=0)[-rank]
    y_med = np.median(tp, axis=0)
    return IntervalPrediction(y_pred=y_med, lower=lower, upper=upper, alpha=alpha)


def adaptive_conformal_stream(
    y_stream_true: np.ndarray,
    y_stream_pred: np.ndarray,
    init_scores: np.ndarray,
    target_alpha: float = 0.10,
    gamma: float = 0.05,
) -> IntervalPrediction:
    """Adaptive Conformal Inference (ACI) updating alpha_t online under distribution shift."""
    history_scores = list(np.abs(np.asarray(init_scores, dtype=np.float64)).ravel())
    yt = np.asarray(y_stream_true, dtype=np.float64)
    yp = np.asarray(y_stream_pred, dtype=np.float64)
    alpha_t = float(target_alpha)

    lowers = np.zeros_like(yp)
    uppers = np.zeros_like(yp)

    for t in range(len(yp)):
        eff_alpha = min(max(alpha_t, 1e-3), 0.999)
        q_hat = _conformal_quantile(np.asarray(history_scores), eff_alpha)
        lowers[t] = yp[t] - q_hat
        uppers[t] = yp[t] + q_hat

        # Online miscoverage feedback (0 if covered, 1 if missed)
        err_t = 0.0 if (lowers[t] <= yt[t] <= uppers[t]) else 1.0
        alpha_t = alpha_t + gamma * (target_alpha - err_t)
        history_scores.append(abs(yt[t] - yp[t]))

    return IntervalPrediction(y_pred=yp, lower=lowers, upper=uppers, alpha=target_alpha)
