import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.ensemble import validate_predictions
from scripts.training_progress import CUTOFFS, SEEDS, VARIANTS, progress, training_folds


def test_progress_ignores_partial_empty_and_unrelated_files(tmp_path):
    (tmp_path / "artifacts").mkdir()
    split = Path("artifacts/splits.json").read_bytes()
    (tmp_path / "artifacts/splits.json").write_bytes(split)
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for name in ("cnn-42-0.pt", "ssl-42-0.tmp", "other.pt"):
        (folder / name).write_bytes(b"saved")
    (folder / "hybrid-42-0.pt").touch()
    missing = progress(tmp_path)
    assert len(missing) == 149
    assert missing[0] == "hybrid-42-0.pt"


def test_prediction_coverage():
    split = json.loads(Path("artifacts/splits.json").read_text())
    rows = [
        (cell, model, seed, cutoff, index, 500, 510)
        for index, fold in enumerate(training_folds(split))
        for cell in fold["val"]
        for model in VARIANTS
        for seed in SEEDS
        for cutoff in CUTOFFS
    ]
    frame = pd.DataFrame(
        rows, columns=["cell_id", "model", "seed", "cutoff", "fold", "actual", "eol"]
    )
    features = pd.DataFrame({"cycle_life": 500}, index=frame.cell_id.unique())
    validate_predictions(frame, split, features)
    with pytest.raises(ValueError, match="Missing"):
        validate_predictions(frame[frame.cutoff != 20], split, features)
    frame.loc[0, "fold"] = 5
    with pytest.raises(ValueError, match="wrong validation fold"):
        validate_predictions(frame, split, features)


def test_saved_holdout_scores():
    from src.evaluation.stats import regression_metrics

    folder = Path("artifacts")
    splits = json.loads((folder / "splits.json").read_text())
    predictions = pd.read_csv(folder / "neural_predictions.csv")
    labels = predictions.groupby("cell_id").actual.first()
    validate_predictions(predictions, splits, labels.to_frame("cycle_life"))
    table = pd.read_csv(folder / "ensemble_cells.csv", index_col="cell_id")
    saved = json.loads((folder / "ensemble.json").read_text())
    weights = pd.Series(saved["weights"])
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= 0).all()
    assert (table[weights.index] @ weights).tolist() == pytest.approx(table["stack"].tolist())
    for row in saved["results"]:
        ids = splits["severson"][row["split"]]
        metrics = regression_metrics(labels.loc[ids], table.loc[ids, row["model"]])
        for key, value in metrics.items():
            assert row[key] == pytest.approx(value, abs=1e-8)
