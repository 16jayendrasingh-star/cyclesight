"""Pydantic v2 schemas for the CycleSight FastAPI inference service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: list[str]
    compute_policy: str = "cpu_inference_only"


class PredictRequest(BaseModel):
    cell_id: str = Field(..., examples=["DEMO_FAST_LFP_01"])
    cutoff_k: int = Field(default=100, ge=10, le=200)
    nominal_capacity_ah: float = Field(default=1.1, gt=0)
    features: dict[str, float] = Field(
        ...,
        description="Early-cycle electrochemical feature dictionary computed up to cutoff_k.",
    )
    nominal_coverage: float = Field(default=0.90, ge=0.50, le=0.99)


class TrajectoryPoint(BaseModel):
    cycle: int
    soh_median: float
    soh_low: float
    soh_high: float


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float


class PredictResponse(BaseModel):
    cell_id: str
    cutoff_k: int
    predicted_eol_cycles: float
    predicted_rul_cycles: float
    interval_low_cycles: float
    interval_high_cycles: float
    nominal_coverage: float
    knee_point_cycle: float
    model_name: str
    trajectory: list[TrajectoryPoint]
    top_contributions: list[FeatureContribution]
