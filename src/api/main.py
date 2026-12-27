"""FastAPI backend serving CycleSight battery early-cycle predictions, benchmarks, and model card."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import src
from src.api.schemas import (
    FeatureContribution,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrajectoryPoint,
)
from src.config import REPO_ROOT

ARTIFACTS_DIR = Path(
    os.environ.get(
        "CYCLESIGHT_ARTIFACTS", os.environ.get("DRONA_ARTIFACTS", REPO_ROOT / "artifacts")
    )
)

app = FastAPI(
    title="CycleSight Battery Early-Cycle RUL API",
    version=src.__version__,
    description="Physics-informed, conformal-calibrated battery lifetime & SOH trajectory inference.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json_if_exists(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _build_monotonic_soh_curve(
    eol: float, cutoff_k: int, low: float, high: float
) -> list[TrajectoryPoint]:
    """Generate a smooth monotonic empirical-shape SOH trajectory fan for visualization."""
    points: list[TrajectoryPoint] = []
    horizon_end = max(int(math.ceil(high * 1.05)), cutoff_k + 50)
    cycles = np.unique(np.linspace(1, horizon_end, 40, dtype=int))

    def _soh(c: float, n_eol: float) -> float:
        x = max(c, 0.0) / max(n_eol, 1.0)
        # Smooth knee-shape empirical fade curve passing through 0.80 at x=1.0
        drop = 0.05 * x + 0.15 * (x**3.2)
        return float(np.clip(1.0 - drop, 0.40, 1.0))

    for c in cycles:
        cf = float(c)
        points.append(
            TrajectoryPoint(
                cycle=int(c),
                soh_median=round(_soh(cf, eol), 4),
                soh_low=round(_soh(cf, low), 4),
                soh_high=round(_soh(cf, high), 4),
            )
        )
    return points


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    models_dir = ARTIFACTS_DIR / "models"
    loaded = (
        sorted({p.stem for p in models_dir.glob("serving*") if p.suffix in {".json", ".joblib"}})
        if models_dir.exists()
        else []
    )
    return HealthResponse(status="ok", version=src.__version__, models_loaded=loaded)


@app.get("/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    data = _load_json_if_exists(ARTIFACTS_DIR / "benchmarks.json")
    if data is None:
        return {"status": "pending_training", "results": []}
    for key in (
        "serving_audit",
        "interval_audit",
        "domain_intervals",
        "feature_groups",
        "paired_tests",
        "seed_metrics",
        "trajectory_summary",
        "label_summary",
        "support_study",
        "lodo",
        "transfer",
        "ensemble",
        "published_split/benchmarks",
        "ablations",
    ):
        item = _load_json_if_exists(ARTIFACTS_DIR / f"{key}.json")
        if item:
            data[key.split("/")[0]] = item.get("results", [])
    return data


@app.get("/ablations")
def get_ablations() -> dict[str, Any]:
    data = _load_json_if_exists(ARTIFACTS_DIR / "ablations.json")
    if data is None:
        return {"status": "pending_training", "results": []}
    return data


@app.get("/model-card")
def get_model_card() -> dict[str, Any]:
    data = _load_json_if_exists(ARTIFACTS_DIR / "model_card.json")
    if data is None:
        return {
            "project": "CycleSight Battery Early-Cycle Degradation & RUL Predictor",
            "version": src.__version__,
            "status": "scaffold_ready_awaiting_training_artifacts",
        }
    return data


@app.get("/cells/{cell_id}/diagnostics/{cutoff}")
def cell_diagnostics(cell_id: str, cutoff: int):
    source = ARTIFACTS_DIR / "explanations.json"
    if not source.is_file():
        source = ARTIFACTS_DIR / "cell_maps.json"
    maps = _load_json_if_exists(source) or {}
    result = maps.get(cell_id, {}).get(str(cutoff), {}).copy()
    if result and "attention" in result:
        heads = np.asarray(result["attention"])
        if heads.ndim == 2:
            result["attention"] = heads.mean(axis=0).tolist()
    if cutoff == 100 and (ARTIFACTS_DIR / "shap_log10.csv").is_file():
        with (ARTIFACTS_DIR / "shap_log10.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.pop("cell_id") != cell_id:
                    continue
                values = {key: float(value) for key, value in row.items() if value}
                result["shap"] = [
                    {"feature": key, "log10_cycles": value}
                    for key, value in sorted(
                        values.items(), key=lambda item: abs(item[1]), reverse=True
                    )[:6]
                ]
                break
    return result


@app.get("/cells/samples")
def get_sample_cells() -> dict[str, Any]:
    data = _load_json_if_exists(ARTIFACTS_DIR / "sample_cells.json")
    if data is None:
        return {"samples": []}
    return data


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict EOL, rolling RUL, conformal interval, and monotonic SOH fan from early features."""
    model_path = ARTIFACTS_DIR / "models" / "serving_bundle.joblib"
    specific = model_path.with_name(f"serving_k{req.cutoff_k}.joblib")
    if specific.exists() or specific.with_suffix(".json").exists():
        model_path = specific
    portable = model_path.with_suffix(".json")
    if not model_path.exists() and not portable.exists():
        raise HTTPException(
            status_code=503,
            detail="No trained serving_bundle.joblib found yet. Complete Phase 2+ training first.",
        )

    if portable.exists():
        bundle = json.loads(portable.read_text(encoding="utf-8"))
    else:
        bundle = joblib.load(model_path)
    feature_cols = bundle["feature_cols"]
    q_by_alpha = bundle["conformal_q_log10"]

    if req.cutoff_k != bundle["cutoff_k"]:
        raise HTTPException(422, "Observation cutoff differs from the trained model.")
    if not set(feature_cols).intersection(req.features):
        raise HTTPException(422, "Provide at least one recognized feature.")
    if any(not math.isfinite(value) for value in req.features.values()):
        raise HTTPException(422, "Features must be finite.")
    x_row = np.array([[req.features.get(c, np.nan) for c in feature_cols]], dtype=np.float64)
    if portable.exists():
        filled = np.where(np.isnan(x_row[0]), bundle["median"], x_row[0])
        transformed = (filled - bundle["mean"]) / bundle["scale"]
        raw = transformed * bundle["coef"]
        pred_log = float(bundle["intercept"] + raw.sum())
    else:
        pipe = bundle["pipeline"]
        pred_log = float(pipe.predict(x_row)[0])
        raw = None
        if hasattr(pipe[-1], "coef_"):
            raw = pipe[-1].coef_ * pipe[:-1].transform(x_row)[0]
    alpha_key = f"{1.0 - req.nominal_coverage:.2f}"
    if alpha_key not in q_by_alpha or not math.isclose(
        float(alpha_key), 1.0 - req.nominal_coverage
    ):
        raise HTTPException(422, "Unsupported coverage for this model.")
    q_hat = float(q_by_alpha[alpha_key])

    eol = float(10.0 ** np.clip(pred_log, 0.0, 5.0))
    low = float(10.0 ** np.clip(pred_log - q_hat, 0.0, 5.0))
    high = float(10.0 ** np.clip(pred_log + q_hat, 0.0, 5.0))
    rul = max(eol - float(req.cutoff_k), 0.0)
    knee = round(0.72 * eol, 1)

    contribs: list[FeatureContribution] = []
    if raw is not None:
        order = np.argsort(np.abs(raw))[::-1][:6]
        for idx in order:
            col = feature_cols[int(idx)]
            if col not in req.features:
                continue
            contribs.append(
                FeatureContribution(
                    feature=col,
                    value=float(req.features.get(col, float("nan"))),
                    contribution=round(float(raw[int(idx)]), 4),
                )
            )

    return PredictResponse(
        cell_id=req.cell_id,
        cutoff_k=req.cutoff_k,
        predicted_eol_cycles=round(eol, 1),
        predicted_rul_cycles=round(rul, 1),
        interval_low_cycles=round(low, 1),
        interval_high_cycles=round(high, 1),
        nominal_coverage=req.nominal_coverage,
        knee_point_cycle=knee,
        model_name=str(bundle.get("model_name", "serving_model")),
        trajectory=_build_monotonic_soh_curve(eol, req.cutoff_k, low, high),
        top_contributions=contribs,
    )
