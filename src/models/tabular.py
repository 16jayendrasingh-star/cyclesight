"""Tier 1 tabular ML & Bayesian baseline registry (all strictly CPU-friendly).

Includes Ridge, ElasticNet, SVR (RBF), Composite-Kernel Gaussian Process Regression
(Matérn + WhiteNoise, returning analytical posterior std for UQ comparison),
LightGBM, XGBoost, and CatBoost.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.models.baselines import PredictionBundle

META_COLS = {"cell_id", "dataset", "chemistry", "batch", "cycle_life", "cutoff_k", "qc_flag"}


def get_feature_columns(df: pd.DataFrame, include_temperature: bool = True) -> list[str]:
    """Return numeric model feature columns excluding metadata and optionally thermal features."""
    cols = []
    for c in df.columns:
        if c in META_COLS:
            continue
        if not include_temperature and c.startswith("temp_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def make_tabular_model(name: str, seed: int = 42) -> Pipeline:
    """Instantiate an sklearn Pipeline for the requested Tier 1 model family."""
    key = name.lower()
    if key == "ridge":
        est: Any = RidgeCV(alphas=np.logspace(-3, 4, 40))
    elif key == "elasticnet":
        est = ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95],
            alphas=np.logspace(-5, 1, 80),
            cv=5,
            max_iter=10000,
            random_state=seed,
        )
    elif key == "svr":
        est = SVR(kernel="rbf", C=1.5, epsilon=0.02, gamma="scale")
    elif key == "gpr":
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=1.0, length_scale_bounds=(1e-1, 1e3), nu=1.5
        ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e0))
        est = GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=seed
        )
    elif key == "lightgbm":
        import lightgbm as lgb

        est = lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
    elif key == "xgboost":
        import xgboost as xgb

        est = xgb.XGBRegressor(
            n_estimators=250,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            device="cpu",  # Strictly CPU locally
        )
    elif key == "catboost":
        from catboost import CatBoostRegressor

        est = CatBoostRegressor(
            iterations=350,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            random_seed=seed,
            verbose=0,
            thread_count=1,
            task_type="CPU",
        )
    else:
        raise ValueError(f"Unknown tabular model '{name}'")

    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if key in {"ridge", "elasticnet", "svr", "gpr"}:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", est))
    return Pipeline(steps)


def fit_predict_tabular(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    include_temperature: bool = True,
    seed: int = 42,
) -> tuple[Pipeline, PredictionBundle]:
    """Fit a Tier 1 model in log10(cycle_life) space and predict on test_df."""
    cols = (
        feature_cols
        if feature_cols is not None
        else get_feature_columns(train_df, include_temperature=include_temperature)
    )
    # Drop columns that are completely NaN in the training fold
    cols = [c for c in cols if c in test_df.columns and train_df[c].notna().any()]
    if not cols:
        raise ValueError("No non-empty feature columns available in training fold")

    y_tr_cyc = train_df["cycle_life"].to_numpy(dtype=np.float64)
    y_te_cyc = test_df["cycle_life"].to_numpy(dtype=np.float64)
    y_tr_log = np.log10(np.maximum(y_tr_cyc, 1.0))
    y_te_log = np.log10(np.maximum(y_te_cyc, 1.0))

    pipe = make_tabular_model(model_name, seed=seed)
    pipe.fit(train_df[cols], y_tr_log)

    y_std_log: np.ndarray | None = None
    if model_name.lower() == "gpr":
        x_te = pipe[:-1].transform(test_df[cols])
        pred_log, y_std_log = pipe[-1].predict(x_te, return_std=True)
    else:
        pred_log = pipe.predict(test_df[cols])

    pred_cyc = np.power(10.0, np.clip(pred_log, 0.0, 5.0))
    return pipe, PredictionBundle(
        cell_ids=test_df["cell_id"].astype(str).tolist(),
        y_true_cycles=y_te_cyc,
        y_pred_cycles=pred_cyc,
        y_true_log10=y_te_log,
        y_pred_log10=pred_log,
        y_std_log10=y_std_log,
    )


def run_cv_oof(
    model_name: str,
    features_df: pd.DataFrame,
    folds: list[dict[str, list[str]]],
    include_temperature: bool = True,
    seed: int = 42,
    factory: Callable[[str, int], Pipeline] | None = None,
) -> tuple[PredictionBundle, dict[str, Any]]:
    """Run cell-grouped CV and return concatenated OOF PredictionBundle + per-fold diagnostics."""
    _ = factory
    df = features_df.set_index("cell_id", drop=False)
    ids: list[str] = []
    yt_c, yp_c, yt_l, yp_l, ys_l = [], [], [], [], []
    has_std = model_name.lower() == "gpr"

    for f in folds:
        tr_ids = [cid for cid in f["train"] if cid in df.index]
        va_ids = [cid for cid in f["val"] if cid in df.index]
        if not tr_ids or not va_ids:
            continue
        _, bundle = fit_predict_tabular(
            model_name,
            df.loc[tr_ids],
            df.loc[va_ids],
            include_temperature=include_temperature,
            seed=seed + int(f["fold"]),
        )
        ids.extend(bundle.cell_ids)
        yt_c.append(bundle.y_true_cycles)
        yp_c.append(bundle.y_pred_cycles)
        yt_l.append(bundle.y_true_log10)
        yp_l.append(bundle.y_pred_log10)
        if has_std and bundle.y_std_log10 is not None:
            ys_l.append(bundle.y_std_log10)

    oof = PredictionBundle(
        cell_ids=ids,
        y_true_cycles=np.concatenate(yt_c),
        y_pred_cycles=np.concatenate(yp_c),
        y_true_log10=np.concatenate(yt_l),
        y_pred_log10=np.concatenate(yp_l),
        y_std_log10=np.concatenate(ys_l) if (has_std and ys_l) else None,
    )
    return oof, {"n_oof": len(ids), "n_folds": len(folds)}
