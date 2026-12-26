"""Fit a nonnegative stack on cell-level out-of-fold predictions, evaluate once by batch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from scripts.training_progress import CUTOFFS, SEEDS, VARIANTS, training_folds
from src.evaluation.stats import regression_metrics
from src.models.tabular import fit_predict_tabular


def validate_predictions(neural, split, features):
    """Require one prediction per planned validation cell, model, seed and cutoff."""
    batches = split["severson"]
    cells = batches["train"] + batches["primary_test"] + batches["secondary_test"]
    folds = training_folds(split)
    validation = [cell for fold in folds for cell in fold["val"]]
    if len(set(cells)) != len(cells) or sorted(validation) != sorted(cells):
        raise ValueError("Validation folds must cover each cell exactly once")
    for fold in folds:
        if set(fold["train"]).intersection(fold["val"]) or not set(fold["train"]) <= set(
            batches["train"]
        ):
            raise ValueError("Training split leaks validation or test cells")
    keys = ["cell_id", "model", "seed", "cutoff"]
    expected = pd.MultiIndex.from_product([cells, VARIANTS, SEEDS, CUTOFFS], names=keys)
    observed = pd.MultiIndex.from_frame(neural[keys])
    if (
        not observed.is_unique
        or len(observed) != len(expected)
        or not observed.isin(expected).all()
    ):
        raise ValueError("Missing, repeated or unexpected neural predictions")
    assignments = {cell: i for i, fold in enumerate(folds) for cell in fold["val"]}
    if not neural.fold.eq(neural.cell_id.map(assignments)).all():
        raise ValueError("Prediction assigned to the wrong validation fold")
    values = neural[["actual", "eol"]].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid lifetime prediction or label")
    if not neural.actual.eq(neural.cell_id.map(features.cycle_life)).all():
        raise ValueError("Lifetime labels disagree with the MATR feature table")


def evaluate(root):
    root = Path(root)
    out = root / "artifacts"
    split = json.loads((out / "splits.json").read_text())
    holdouts = split["severson"]
    neural = pd.read_csv(out / "neural_predictions.csv")
    features = pd.read_parquet(root / "processed/features_matr_k100.parquet").set_index(
        "cell_id", drop=False
    )
    validate_predictions(neural, split, features)
    k = neural[neural.cutoff == 100]
    table = k.pivot_table(index="cell_id", columns="model", values="eol", aggfunc="mean")
    train = features.loc[holdouts["train"]]
    evaluation = holdouts["primary_test"] + holdouts["secondary_test"]
    for model in ["ridge", "lightgbm", "gpr"]:
        for fold in split["matr_cv"] + [{"train": holdouts["train"], "val": evaluation}]:
            _, pred = fit_predict_tabular(
                model, features.loc[fold["train"]], features.loc[fold["val"]], seed=42
            )
            table.loc[pred.cell_ids, model] = pred.y_pred_cycles
    if table.isna().any().any() or (table <= 0).any().any():
        raise ValueError("Missing or nonpositive prediction")
    weights, _ = nnls(table.loc[train.index].to_numpy(), train.cycle_life.to_numpy())
    if weights.sum() <= 0:
        raise ValueError("Degenerate stack")
    weights /= weights.sum()
    result = {"weights": dict(zip(table.columns, weights.tolist(), strict=True)), "results": []}
    table["stack"] = table.to_numpy() @ weights
    for partition in ["primary_test", "secondary_test"]:
        cells = holdouts[partition]
        actual = features.loc[cells].cycle_life.to_numpy()
        for column in table:
            metrics = regression_metrics(actual, table.loc[cells, column].to_numpy())
            result["results"].append({"split": partition, "model": column, **metrics})
    table.to_csv(out / "ensemble_cells.csv")
    (out / "ensemble.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    scores = []
    for (name, seed, kval), frame in neural.groupby(["model", "seed", "cutoff"]):
        for partition in ["primary_test", "secondary_test"]:
            test = frame.loc[frame.cell_id.isin(holdouts[partition])]
            score = regression_metrics(test.actual.to_numpy(), test.eol.to_numpy())
            scores.append(
                dict(
                    model=name,
                    seed=seed,
                    cutoff=kval,
                    split=partition,
                    rmse=score["rmse"],
                    mae=score["mae"],
                )
            )
    pd.DataFrame(scores).groupby(["model", "cutoff", "split"])[["rmse", "mae"]].agg(
        ["mean", "std"]
    ).to_csv(out / "neural_summary.csv")
    return result
