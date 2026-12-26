"""Tier 0 exact Severson et al. (Nature Energy, 2019) reference baselines.

Strictly fits imputation and standardization inside the training split (zero leakage)
and models target y = log10(N_EOL), returning predictions in both log10 and cycle space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.early_cycle import (
    SEVERSON_DISCHARGE_FEATURES,
    SEVERSON_FULL_FEATURES,
    SEVERSON_VARIANCE_FEATURES,
)

TIER0_VARIANTS: dict[str, list[str]] = {
    "severson_variance": SEVERSON_VARIANCE_FEATURES,
    "severson_discharge": SEVERSON_DISCHARGE_FEATURES,
    "severson_full": SEVERSON_FULL_FEATURES,
}


@dataclass
class PredictionBundle:
    """Standardized predictions in both transformed (log10) and linear cycle space."""

    cell_ids: list[str]
    y_true_cycles: np.ndarray
    y_pred_cycles: np.ndarray
    y_true_log10: np.ndarray
    y_pred_log10: np.ndarray
    y_std_log10: np.ndarray | None = None


def build_elasticnet_pipeline(seed: int = 42, cv: int = 5) -> Pipeline:
    """In-fold imputer -> scaler -> ElasticNetCV pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                ElasticNetCV(
                    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99],
                    alphas=np.logspace(-5, 1, 100),
                    cv=cv,
                    max_iter=10000,
                    random_state=seed,
                ),
            ),
        ]
    )


def fit_predict_tier0(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    variant: str = "severson_full",
    seed: int = 42,
    cv: int = 5,
) -> tuple[Pipeline, PredictionBundle]:
    """Fit a Tier 0 Severson ElasticNet variant on train_df and evaluate on test_df."""
    if variant not in TIER0_VARIANTS:
        raise ValueError(f"Unknown Tier 0 variant '{variant}'. Expected {list(TIER0_VARIANTS)}")
    cols = [c for c in TIER0_VARIANTS[variant] if c in train_df.columns and c in test_df.columns]
    if not cols:
        raise ValueError(f"No usable features found for variant '{variant}'")

    y_tr_cyc = train_df["cycle_life"].to_numpy(dtype=np.float64)
    y_te_cyc = test_df["cycle_life"].to_numpy(dtype=np.float64)
    y_tr_log = np.log10(np.maximum(y_tr_cyc, 1.0))
    y_te_log = np.log10(np.maximum(y_te_cyc, 1.0))

    effective_cv = min(cv, max(2, len(train_df) // 5))
    pipe = build_elasticnet_pipeline(seed=seed, cv=effective_cv)
    pipe.fit(train_df[cols], y_tr_log)

    pred_log = pipe.predict(test_df[cols])
    pred_cyc = np.power(10.0, np.clip(pred_log, 0.0, 5.0))
    return pipe, PredictionBundle(
        cell_ids=test_df["cell_id"].astype(str).tolist(),
        y_true_cycles=y_te_cyc,
        y_pred_cycles=pred_cyc,
        y_true_log10=y_te_log,
        y_pred_log10=pred_log,
    )
