"""Guard the audit data and the demo against split and display regressions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts.complete_audit import budget_summary
from src.api.main import app
from src.uq.conformal import cv_plus_intervals

OUT = Path("artifacts")


def test_held_out_tail_does_not_interpolate():
    y = np.arange(1, 42, dtype=float)
    pred = np.zeros_like(y)
    paired = np.zeros((41, 2))
    interval = cv_plus_intervals(y, pred, paired, alpha=0.1)
    np.testing.assert_allclose(interval.lower, [-38.0, -38.0])
    np.testing.assert_allclose(interval.upper, [38.0, 38.0])
    with pytest.raises(ValueError):
        cv_plus_intervals(y, pred, paired[:4], alpha=0.1)
    with pytest.raises(ValueError):
        cv_plus_intervals(y, pred, paired, alpha=0.0)


def test_diagnostics_and_coverage_match_demo():
    with TestClient(app) as client:
        bench = client.get("/benchmarks").json()
        sample = client.get("/cells/samples").json()["samples"][0]
        results = bench["serving_audit"]
        assert len(results) == 18
        assert len(bench["trajectory_summary"]) == 8
        assert len(bench["label_summary"]) == 8
        for row in results:
            assert row["coverage"] == pytest.approx(row["covered"] / row["n"])
        assert all(row["n"] == 43 for row in results)
        assert len(bench["domain_intervals"]) >= 20
        for k in (10, 100):
            response = client.get(f"/cells/{sample['cell_id']}/diagnostics/{k}")
            assert response.status_code == 200
            body = response.json()
            grid = np.array(body["voltage_sensitivity"])
            assert grid.shape == (k, 40)
            assert grid.min() >= 0 and grid.max() <= 255
            assert len(body["attention"]) == len(body["sensitivity"]) == k
            assert len(body["soh"]) == 64
            assert bool(body.get("shap")) == (k == 100)


def test_completed_label_budget_is_paired():
    batches = json.loads((OUT / "splits.json").read_text())["severson"]
    meta = (
        pd.read_csv(OUT / "neural_predictions.csv")
        .groupby("cell_id")
        .actual.first()
        .to_frame("cycle_life")
    )
    rows = budget_summary(OUT, batches, meta)
    assert len(rows) == 8
    assert set(row["labels"] for row in rows) == {4, 8}
    trajectories = json.loads((OUT / "trajectory_audit.json").read_text())["results"]
    assert len(trajectories) == 40
    for row in trajectories:
        assert row["n"] == len(batches[row["split"]])
        assert row["transitions"] == 63 * row["n"]
        assert 0 <= row["increases"] <= row["transitions"]


def test_archive_censoring(tmp_path):
    from src.data.batteryml_adapter import iter_battery_archive_cells

    def write(capacity):
        pd.DataFrame({"cycle_index": np.arange(1, 131), "discharge_capacity (ah)": capacity}).iloc[
            ::-1
        ].to_csv(tmp_path / "cell_cycle_data.csv", index=False)
        return next(iter_battery_archive_cells(tmp_path, "HNEI"))

    censored = write(np.ones(130))
    assert "censored" in censored.qc_flag
    observed = write(np.r_[np.ones(112), np.full(18, 0.7)])
    assert observed.cycle_life == 113
    assert observed.qc_flag == "ok"
    assert list(observed.cycle_index) == list(range(1, 131))


def test_budget_summary_rejects_holdout_contamination(tmp_path):
    batches = json.loads((OUT / "splits.json").read_text())["severson"]
    frame = pd.read_csv(OUT / "label_budget.csv")
    metadata = frame.groupby("cell_id").actual.first().to_frame("cycle_life")
    frame.loc[0, "cell_id"] = batches["train"][0]
    frame.to_csv(tmp_path / "label_budget.csv", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        budget_summary(tmp_path, batches, metadata)
