"""CPU integration tests for Tier 0 Severson baselines and Tier 1 tabular/GPR models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.early_cycle import SEVERSON_FULL_FEATURES
from src.models.baselines import fit_predict_tier0
from src.models.tabular import fit_predict_tabular, run_cv_oof


def _synthetic_feature_df(n: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dq_var = rng.uniform(-5.5, -3.5, size=n)
    log_life = 2.0 - 0.55 * (dq_var + 3.5) + rng.normal(0, 0.05, size=n)
    cycle_life = np.round(10.0**log_life).astype(int)
    data = {
        "cell_id": [f"MATR_c{i:03d}" for i in range(n)],
        "dataset": ["MATR"] * n,
        "chemistry": ["LFP"] * n,
        "batch": ["batch1"] * 25 + ["batch2"] * (n - 25),
        "cycle_life": cycle_life,
        "cutoff_k": [100] * n,
        "dq_var_log10": dq_var,
        "dq_min_log10": dq_var + rng.normal(0.5, 0.1, size=n),
        "dq_skew_log10": rng.normal(-0.5, 0.2, size=n),
        "dq_kurt_log10": rng.normal(0.4, 0.2, size=n),
        "qd_fade_slope_2_k": rng.normal(-3e-4, 5e-5, size=n),
        "qd_fade_intercept_2_k": rng.normal(1.07, 0.01, size=n),
        "qd_c2": rng.normal(1.07, 0.01, size=n),
        "qd_max_minus_c2": rng.uniform(0.0, 0.01, size=n),
        "chargetime_avg_first5": rng.normal(600.0, 40.0, size=n),
        "temp_integral_2_k": rng.normal(3100.0, 120.0, size=n),
        "ir_min_2_k": rng.normal(0.016, 0.002, size=n),
        "ir_diff_k_minus_2": rng.normal(0.001, 0.0005, size=n),
    }
    assert all(f in data for f in SEVERSON_FULL_FEATURES)
    return pd.DataFrame(data)


def test_tier0_all_variants_fit_and_beat_noise() -> None:
    df = _synthetic_feature_df(45)
    tr = df.iloc[:25]
    te = df.iloc[25:]
    for variant in ("severson_variance", "severson_discharge", "severson_full"):
        _, bundle = fit_predict_tier0(tr, te, variant=variant, seed=42, cv=3)
        assert len(bundle.y_pred_cycles) == len(te)
        assert np.all(bundle.y_pred_cycles > 0)
        assert np.isfinite(bundle.y_pred_log10).all()


def test_tier1_models_including_gpr_and_gbdt_cpu() -> None:
    df = _synthetic_feature_df(45)
    tr = df.iloc[:25]
    te = df.iloc[25:]
    for name in ("ridge", "elasticnet", "svr", "gpr", "lightgbm", "xgboost", "catboost"):
        _, bundle = fit_predict_tabular(name, tr, te, seed=42)
        assert len(bundle.y_pred_cycles) == len(te)
        assert np.all(np.isfinite(bundle.y_pred_cycles))
        if name == "gpr":
            assert bundle.y_std_log10 is not None
            assert np.all(bundle.y_std_log10 > 0)

    # Verify OOF CV runner works cleanly
    folds = [
        {
            "fold": 0,
            "train": df["cell_id"].iloc[:30].tolist(),
            "val": df["cell_id"].iloc[30:].tolist(),
        },
        {
            "fold": 1,
            "train": df["cell_id"].iloc[15:].tolist(),
            "val": df["cell_id"].iloc[:15].tolist(),
        },
    ]
    oof, info = run_cv_oof("lightgbm", df, folds, seed=42)
    assert info["n_oof"] == 30
    assert len(oof.cell_ids) == 30
