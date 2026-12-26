"""Unit tests for knee-point detection, early-cycle features, conformal UQ, stats, and API."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.evaluation.latex_tables import df_to_latex_booktabs
from src.evaluation.stats import (
    holm_bonferroni,
    paired_bootstrap_delta_rmse,
    paired_wilcoxon_abs_error,
    regression_metrics,
)
from src.features.early_cycle import extract_cell_features
from src.features.knee import detect_knee_bacon_watts
from src.uq.conformal import (
    adaptive_conformal_stream,
    cv_plus_intervals,
    normalized_conformal_intervals,
    split_conformal_intervals,
)
from src.uq.metrics import crps_gaussian, evaluate_intervals


def test_bacon_watts_recovers_true_knee() -> None:
    cycles = np.arange(1, 501, dtype=np.float64)
    true_knee = 320.0
    soh = 1.0 - 0.00015 * cycles - 0.0012 * np.maximum(cycles - true_knee, 0.0)
    rng = np.random.default_rng(0)
    est = detect_knee_bacon_watts(cycles, soh + rng.normal(0, 0.002, size=len(cycles)))
    assert abs(est - true_knee) < 25.0


def test_early_cycle_features_and_temperature_ablation() -> None:
    k = 100
    v_grid = np.linspace(2.0, 3.6, 400)
    c_idx = np.arange(1, k + 1)
    cyc_df = pd.DataFrame(
        {
            "cell_id": ["C1"] * k,
            "dataset": ["MATR"] * k,
            "cycle_index": c_idx,
            "q_discharge_ah": 1.08 - 0.0003 * c_idx,
            "q_charge_ah": 1.08 - 0.0003 * c_idx,
            "soh": (1.08 - 0.0003 * c_idx) / 1.1,
            "ir_ohm": 0.016 + 1e-5 * c_idx,
            "t_avg_c": 31.0 + 0.01 * c_idx,
            "t_min_c": 30.0 + 0.005 * c_idx,
            "t_max_c": 33.0 + 0.015 * c_idx,
            "charge_time_s": 600.0 + 0.2 * c_idx,
        }
    )
    # Construct smooth sigmoid-like LFP discharge curves shifting slightly over cycles
    q_grid = np.zeros((k, len(v_grid)), dtype=np.float32)
    for i in range(k):
        shift = 0.0006 * i
        q_grid[i] = (1.08 - 0.0003 * i) / (1.0 + np.exp(-12.0 * (v_grid - (3.2 - shift))))

    f_with_t = extract_cell_features(cyc_df, q_grid, v_grid, cutoff_k=100, include_temperature=True)
    f_no_t = extract_cell_features(cyc_df, q_grid, v_grid, cutoff_k=100, include_temperature=False)

    assert "dq_var_log10" in f_with_t and np.isfinite(f_with_t["dq_var_log10"])
    assert "dqdv_peak_v_shift" in f_with_t and np.isfinite(f_with_t["dqdv_peak_v_shift"])
    assert "temp_integral_2_k" in f_with_t
    assert "temp_integral_2_k" not in f_no_t


def test_conformal_coverage_in_exchangeable_simulation() -> None:
    rng = np.random.default_rng(123)
    y_cal = rng.normal(0.0, 1.0, size=400)
    yp_cal = y_cal + rng.normal(0.0, 0.25, size=400)
    y_te = rng.normal(0.0, 1.0, size=400)
    yp_te = y_te + rng.normal(0.0, 0.25, size=400)

    iv = split_conformal_intervals(y_cal, yp_cal, yp_te, alpha=0.10)
    stats = evaluate_intervals(y_te, iv)
    assert 0.85 <= stats["picp"] <= 0.95

    sig_cal = np.full_like(yp_cal, 0.25)
    sig_te = np.full_like(yp_te, 0.25)
    niv = normalized_conformal_intervals(y_cal, yp_cal, sig_cal, yp_te, sig_te, alpha=0.10)
    assert 0.85 <= evaluate_intervals(y_te, niv)["picp"] <= 0.95

    # CV+ smoke check
    n_cal, n_te = 40, 20
    tp = np.repeat(yp_te[:n_te][None, :], n_cal, axis=0)
    cv_iv = cv_plus_intervals(y_cal[:n_cal], yp_cal[:n_cal], tp, alpha=0.10)
    assert cv_iv.lower.shape == (n_te,)
    assert np.all(cv_iv.upper >= cv_iv.lower)

    # ACI tracks coverage under sudden variance shift
    shifted_y = rng.normal(0.0, 2.0, size=200)
    shifted_p = np.zeros(200)
    aci = adaptive_conformal_stream(
        shifted_y, shifted_p, np.abs(y_cal[:50] - yp_cal[:50]), target_alpha=0.10, gamma=0.05
    )
    assert 0.78 <= evaluate_intervals(shifted_y, aci)["picp"] <= 0.98

    assert crps_gaussian(y_te, yp_te, sig_te) > 0.0


def test_stats_and_latex_table_helpers() -> None:
    rng = np.random.default_rng(9)
    yt = np.linspace(300, 1500, 50)
    pred_a = yt + rng.normal(0, 140, size=50)
    pred_b = yt + rng.normal(0, 60, size=50)

    m = regression_metrics(yt, pred_b)
    assert m["rmse"] < regression_metrics(yt, pred_a)["rmse"]
    boot = paired_bootstrap_delta_rmse(yt, pred_a, pred_b, n_resamples=2000, seed=42)
    assert boot["delta_rmse_b_minus_a"] < 0
    assert boot["ci_high"] < 0
    wil = paired_wilcoxon_abs_error(yt, pred_a, pred_b)
    assert wil["p_value"] < 0.05
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj[0] <= adj[1] <= adj[2] <= 1.0

    df = pd.DataFrame({"Model": ["A", "B"], "RMSE": [140.2, 61.5], "R2": [0.81, 0.96]})
    tex = df_to_latex_booktabs(
        df, "Test caption", "tab:test", bold_min_cols=("RMSE",), bold_max_cols=("R2",)
    )
    assert r"\textbf{61.50}" in tex
    assert r"\textbf{0.96}" in tex
    assert r"\bottomrule" in tex


def test_fastapi_health_and_metadata_endpoints() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["compute_policy"] == "cpu_inference_only"
    assert client.get("/benchmarks").status_code == 200
    assert client.get("/model-card").status_code == 200
